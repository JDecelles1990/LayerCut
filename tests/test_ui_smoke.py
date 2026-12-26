"""Qt UI smoke tests covering demo project, split/undo/redo, focus policy, and async probe."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QKeyEvent, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit, QSplitter

from layercut.core.editing import TextPreset, compute_fill_frame_scale
from layercut.core.models import (
    BlendMode,
    CalloutStyle,
    ResolutionPreset,
    TextAlign,
    TrackKind,
)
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
        assert "position, size, rotation & opacity" in win.inspector._pins_title_label.text().lower()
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
        win.inspector._callout_text_edit.setPlainText("Montréal • 9:16")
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


def test_smart_object_tracking_ui_pick_target_safety_undo_and_gl_preview(
    tmp_path: Path,
    make_color_clip,
) -> None:
    import threading
    from layercut.ai import TrackProgress, TrackSample
    from layercut.core.editing import add_callout, create_default_project
    from layercut.core.media_probe import probe_media
    from layercut.core.models import Clip

    app = _get_app()
    bg_path = make_color_clip("dark_bg.mp4", "#0F172A", duration=3.0, width=1280, height=720)
    bg_info = probe_media(bg_path)
    project = create_default_project(name="M5 Track UI", resolution=ResolutionPreset.HD_720P, fps=30)
    v1_clip = Clip(source_path=str(bg_path), timeline_start=0.0, duration=3.0, has_audio=True)
    project.tracks[0].clips.append(v1_clip)
    media_list = [bg_info]
    callout = add_callout(
        project,
        text="Subject Pin",
        timeline_start=0.0,
        duration=3.0,
        offset_x=0.0,
        offset_y=0.0,
        style=CalloutStyle.STORY_PILL,
        color="#f59e0b",
    )

    worker_started = threading.Event()
    allow_finish = threading.Event()
    recorded: dict[str, object] = {}

    class _MockTrackerEngine:
        def track_clip(
            self,
            clip,
            selection,
            canvas_size,
            *,
            media_info=None,
            bidirectional=True,
            sample_fps=15.0,
            on_progress=None,
            cancel_event=None,
        ):
            del media_info, bidirectional, sample_fps, cancel_event
            recorded["ref_clip_id"] = clip.id
            recorded["selection"] = selection
            recorded["canvas_size"] = canvas_size
            worker_started.set()
            allow_finish.wait(timeout=4.0)
            if on_progress is not None:
                on_progress(TrackProgress("done", 10, 10, 1.0, 60.0, "done"))
            cw, ch = canvas_size
            # Linear diagonal subject motion from (-240, -120) at t=0.0 to (+240, +120) at t=3.0.
            return [
                TrackSample(
                    timeline_time=t,
                    canvas_x=cw * 0.5 + (-240.0 + 160.0 * t),
                    canvas_y=ch * 0.5 + (-120.0 + 80.0 * t),
                    box_w=80.0,
                    box_h=80.0,
                )
                for t in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
            ]

    win = MainWindow()
    delivered_gens: list[int] = []
    win.preview_panel._worker.frameReady.connect(lambda g, *_args: delivered_gens.append(int(g)))
    try:
        # Guardrail #8: 1280x720 height budget and Animation Pins visible.
        assert win.minimumSizeHint().height() <= 700
        win.resize(1280, 720)
        win.show()
        win.load_demo_result(project, media_list)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)

        # Verify NoFocus on new tracking controls.
        for w in (
            win.inspector._track_pick_btn,
            win.inspector._track_clear_btn,
            win.inspector._track_scale_check,
            win.inspector._track_mode_combo,
            win.inspector._track_cancel_btn,
        ):
            assert w.focusPolicy() == Qt.FocusPolicy.NoFocus

        # Safeguard #3: V1 base clip disables Track Object button with clear tooltip.
        win.timeline.select_clip(v1_clip.id)
        app.processEvents()
        assert win.inspector._track_pick_btn.isEnabled() is False
        assert "v2" in win.inspector._track_pick_btn.toolTip().lower()

        # Select callout, arm pick mode, verify CrossCursor & Esc cancellation.
        win.inspector.set_tracker_engine_factory(_MockTrackerEngine)
        win.timeline.select_callout(callout.id)
        app.processEvents()
        assert win.inspector._track_pick_btn.isEnabled() is True

        win.inspector._track_pick_btn.click()
        app.processEvents()
        assert win.preview_panel.is_track_pick_armed is True
        overlay = win.preview_panel.overlay
        assert overlay.cursor().shape() == Qt.CursorShape.CrossCursor

        assert win.eventFilter(win, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)) is True
        app.processEvents()
        assert win.preview_panel.is_track_pick_armed is False
        assert win.inspector._track_pick_btn.isChecked() is False

        # Safeguard #3: Clicking empty letterbox space while armed emits clear status-bar feedback.
        win.inspector._track_pick_btn.click()
        app.processEvents()
        _send_overlay_mouse(overlay, QEvent.Type.MouseButtonPress, QPointF(2.0, 2.0))
        _send_overlay_mouse(overlay, QEvent.Type.MouseButtonRelease, QPointF(2.0, 2.0), buttons=Qt.MouseButton.NoButton)
        app.processEvents()
        assert win.preview_panel.is_track_pick_armed is False
        assert "no active background video clip" in win.statusBar().currentMessage().lower()

        # Re-arm and drag-box over center of preview; switch selection to V1 mid-flight (target-ID safety!).
        win.timeline.set_playhead(0.0, emit_signal=True)
        app.processEvents()
        win.inspector._track_pick_btn.click()
        app.processEvents()
        cw, ch = win.project.resolution.dimensions
        p0 = QPointF(*canvas_to_widget(cw * 0.5 - 40.0, ch * 0.5 - 40.0, overlay.width(), overlay.height(), cw, ch))
        p1 = QPointF(*canvas_to_widget(cw * 0.5 + 40.0, ch * 0.5 + 40.0, overlay.width(), overlay.height(), cw, ch))

        undo_before = win.undo_stack.count()
        _send_overlay_mouse(overlay, QEvent.Type.MouseButtonPress, p0)
        _send_overlay_mouse(overlay, QEvent.Type.MouseMove, p1)
        _send_overlay_mouse(overlay, QEvent.Type.MouseButtonRelease, p1, buttons=Qt.MouseButton.NoButton)
        app.processEvents()
        assert worker_started.wait(timeout=3.0)

        # Switch selection to V1 mid-flight while worker runs!
        win.timeline.select_clip(v1_clip.id)
        app.processEvents()
        allow_finish.set()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            app.processEvents()
            if len(win.project.callouts[0].keyframes) >= 2:
                break
            time.sleep(0.01)

        live_callout = win.project.callouts[0]
        assert len(live_callout.keyframes) >= 2
        assert win.project.tracks[0].clips[0].keyframes == []  # V1 stayed untouched
        assert win.undo_stack.count() == undo_before + 1

        # Paint callout diamonds cleanly in TimelineWidget.
        win.timeline._canvas.repaint()

        # Verify GLPreviewWidget moves tracked callout across timestamps (0.4s -> 1.2s -> 2.0s).
        centers_x: list[float] = []
        for ts in (0.4, 1.2, 2.0):
            win.timeline.set_playhead(ts, emit_signal=True)
            app.processEvents()
            _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
            rgb = _grab_preview_rgb(win, app)
            amber = (rgb[..., 0] - rgb[..., 2]) > 55.0
            assert amber.any(), f"Missing tracked amber callout in GLPreviewWidget at t={ts}"
            _ys, xs = np.where(amber)
            centers_x.append(float((xs.min() + xs.max()) * 0.5))
        assert centers_x[0] < centers_x[1] < centers_x[2]

        # Single Ctrl+Z undoes tracking pins cleanly and Redo restores them; zero audio resync during playback.
        win.preview_panel.play()
        resyncs = win.preview_panel._audio_player.resync_count
        win.undo_stack.undo()
        app.processEvents()
        assert win.project.callouts[0].keyframes == []
        assert win.preview_panel._audio_player.resync_count == resyncs
        win.undo_stack.redo()
        app.processEvents()
        assert len(win.project.callouts[0].keyframes) >= 2
        win.preview_panel.pause()
    finally:
        win.close()
        app.processEvents()


def test_ai_cutout_vfr_failure_banner_log_prematte_gating_and_gl_neon_glow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_color_clip,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    from PySide6.QtOpenGLWidgets import QOpenGLWidget
    from layercut.ai import write_grayscale_mp4
    from layercut.core.editing import create_default_project
    from layercut.core.media_probe import probe_media
    from layercut.core.models import Clip, CutoutEffect

    app = _get_app()
    bg_path = make_color_clip("mag_bg.mp4", "#aa0055", duration=1.0, width=1280, height=720)
    fg_path = make_color_clip("slate_fg.mp4", "#101828", duration=1.0, width=1280, height=720)
    bg_info = probe_media(bg_path)
    fg_info = probe_media(fg_path)

    project = create_default_project(name="AI Cutout Error & Glow", resolution=ResolutionPreset.HD_720P, fps=30)
    v1 = Clip(source_path=str(bg_path), timeline_start=0.0, duration=1.0)
    v2 = Clip(source_path=str(fg_path), timeline_start=0.0, duration=1.0, blend_mode=BlendMode.NORMAL)
    project.tracks[0].clips.append(v1)
    project.tracks[1].clips.append(v2)

    class _FailAtFivePercentEngine:
        @property
        def active_provider_label(self) -> str:
            return "GPU (DirectML)"

        def generate_matte(self, source_path, output_matte_path, *, media_info=None, on_progress=None, cancel_event=None):
            del source_path, output_matte_path, media_info, cancel_event
            if on_progress is not None:
                from layercut.ai import MatteProgress
                on_progress(MatteProgress("inferring", 1, 20, 0.05, 10.0, 1.9, "GPU (DirectML)"))
            raise RuntimeError("simulated 5% encoder error")

    win = MainWindow()
    delivered_gens: list[int] = []
    win.preview_panel._worker.frameReady.connect(lambda g, *_args: delivered_gens.append(int(g)))
    try:
        assert win.minimumSizeHint().height() <= 700
        win.resize(1280, 720)
        win.show()
        win.load_demo_result(project, [bg_info, fg_info])
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)

        # Select V2 with no matte yet: toggles must be disabled and inline hint visible.
        win.timeline.select_clip(v2.id)
        app.processEvents()
        assert win.inspector._ai_hint_label.isVisible() is True
        assert "generate ai cutout first" in win.inspector._ai_hint_label.text().lower()
        assert win.inspector._remove_bg_check.isEnabled() is False
        assert win.inspector._outline_enabled_check.isEnabled() is False

        # Trigger a 5% failure: error label becomes visible and traceback lands in ai_cutout.log.
        win.inspector.set_matte_engine_factory(_FailAtFivePercentEngine)
        win.inspector._ai_generate_btn.click()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            app.processEvents()
            if win.inspector._ai_error_label.isVisible():
                break
            time.sleep(0.01)

        assert win.inspector._ai_error_label.isVisible() is True
        assert "simulated 5% encoder error" in win.inspector._ai_error_label.text()
        assert win.inspector._ai_progress_box.isVisible() is False
        assert win.inspector._ai_generate_btn.isEnabled() is True
        log_path = tmp_path / "localappdata" / "LayerCut" / "logs" / "ai_cutout.log"
        assert log_path.is_file()
        assert "simulated 5% encoder error" in log_path.read_text(encoding="utf-8")

        # Attach a valid matte MP4, verify glGetError()==0, background removal, cyan outline,
        # keep-background outline, and outer Gaussian glow > 0 vs 0 glow!
        matte_file = tmp_path / "subj_matte.mp4"
        gray = np.zeros((720, 1280), dtype=np.uint8)
        gray[160:560, 440:840] = 255
        write_grayscale_mp4(matte_file, [gray] * 15, fps=30.0)

        live_v2 = win.project.tracks[1].clips[0]
        live_v2.cutout = CutoutEffect(
            enabled=True,
            remove_background=True,
            outline_enabled=True,
            outline_color="#00f5ff",
            outline_thickness=8,
            outline_glow=24,
            matte_path=str(matte_file),
        )
        win._refresh_inspector()
        win.preview_panel.request_refresh()
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)

        assert win.inspector._ai_hint_label.isVisible() is False
        assert win.inspector._remove_bg_check.isEnabled() is True
        assert win.inspector._outline_enabled_check.isEnabled() is True

        glw = win.preview_panel.findChild(QOpenGLWidget)
        assert glw is not None
        rgb_glow24 = _grab_preview_rgb(win, app)
        glw.makeCurrent()
        gl_err_glow24 = glw.context().functions().glGetError()
        glw.doneCurrent()
        assert gl_err_glow24 == 0

        # Both magenta V1 background and bright cyan neon outline/halo must appear.
        mag_bg_px = int(((rgb_glow24[..., 0] > 130) & (rgb_glow24[..., 2] > 60) & (rgb_glow24[..., 1] < 40)).sum())
        cyan_glow24_px = int(((rgb_glow24[..., 1] > 120) & (rgb_glow24[..., 2] > 140) & (rgb_glow24[..., 0] < 110)).sum())
        assert mag_bg_px > 5000
        assert cyan_glow24_px > 1500

        # Turning off glow (outline_glow=0) noticeably reduces outer cyan halo pixels!
        win.inspector._outline_glow_spin.setValue(0)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
        rgb_glow0 = _grab_preview_rgb(win, app)
        cyan_glow0_px = int(((rgb_glow0[..., 1] > 120) & (rgb_glow0[..., 2] > 140) & (rgb_glow0[..., 0] < 110)).sum())
        halo_diff_px = int(((rgb_glow24[..., 1] - rgb_glow0[..., 1]) > 15.0).sum())
        assert cyan_glow24_px > cyan_glow0_px + 150
        assert halo_diff_px > 2000

        # Toggling remove_background=False still renders bright cyan neon outline over foreground bg!
        win.inspector._remove_bg_check.setChecked(False)
        win.inspector._outline_glow_spin.setValue(18)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
        rgb_keepbg = _grab_preview_rgb(win, app)
        cyan_keepbg_px = int(((rgb_keepbg[..., 1] > 120) & (rgb_keepbg[..., 2] > 140) & (rgb_keepbg[..., 0] < 110)).sum())
        assert cyan_keepbg_px > 1200
    finally:
        win.close()
        app.processEvents()


def test_color_grade_capcut_fx_beat_markers_live_gl_no_audio_resync_and_undo(
    tmp_path: Path,
    make_color_clip,
) -> None:
    import av
    from PySide6.QtOpenGLWidgets import QOpenGLWidget
    from layercut.core.editing import add_marker, create_default_project
    from layercut.core.media_probe import probe_media
    from layercut.core.models import Clip

    app = _get_app()

    # Synthesize a 3.0s 120 BPM drum-pulse WAV + a 2.0s silent video clip without audio.
    sr = 44100
    n_samples = sr * 3
    t_arr = np.arange(n_samples, dtype=np.float32) / float(sr)
    audio = 0.01 * np.sin(2.0 * np.pi * 220.0 * t_arr)
    for bt in (0.5, 1.0, 1.5, 2.0, 2.5):
        dt = t_arr - bt
        m = (dt >= 0.0) & (dt < 0.14)
        audio[m] += 0.85 * np.exp(-dt[m] * 28.0) * np.sin(2.0 * np.pi * 85.0 * dt[m])
    pcm = np.rint(np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    beat_wav = tmp_path / "beats_120.wav"
    with av.open(str(beat_wav), mode="w") as container:
        st = container.add_stream("pcm_s16le", rate=sr)
        st.layout = "mono"
        fr = av.AudioFrame.from_ndarray(pcm[None, :], format="s16", layout="mono")
        fr.sample_rate = sr
        for pkt in st.encode(fr):
            container.mux(pkt)
        for pkt in st.encode(None):
            container.mux(pkt)

    v1_path = make_color_clip("m6_base.mp4", "#336699", duration=3.0, width=1280, height=720)
    v1_info = probe_media(v1_path)
    a1_info = probe_media(beat_wav)

    project = create_default_project(name="M6 UI Test", resolution=ResolutionPreset.HD_720P, fps=30)
    v1_clip = Clip(source_path=str(v1_path), timeline_start=0.0, duration=3.0, has_audio=True)
    a1_clip = Clip(source_path=str(beat_wav), timeline_start=0.0, duration=3.0, has_audio=True)
    project.tracks[0].clips.append(v1_clip)
    project.tracks[4].clips.append(a1_clip)
    manual_marker = add_marker(project, 0.25, label="Hook", color="#f59e0b", kind="manual")

    win = MainWindow()
    delivered_gens: list[int] = []
    win.preview_panel._worker.frameReady.connect(lambda g, *_args: delivered_gens.append(int(g)))
    try:
        # Rule #8: Height budget <= 700 and Animation Pins visible without scrolling at 1280x720
        assert win.minimumSizeHint().height() <= 700
        win.resize(1280, 720)
        win.show()
        win.load_demo_result(project, [v1_info, a1_info])
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)

        win.timeline.select_clip(v1_clip.id)
        app.processEvents()

        vp = win.inspector._scroll_area.viewport()
        pin_btn = win.inspector._pin_add_btn
        assert 0 <= pin_btn.mapTo(vp, pin_btn.rect().topLeft()).y() < pin_btn.mapTo(vp, pin_btn.rect().bottomLeft()).y() <= vp.height()

        # Verify NoFocus on all new Color, FX, Beat, and Timeline Beats buttons/sliders
        for w in (
            win.inspector._reset_color_btn,
            win.inspector._exposure_slider,
            win.inspector._contrast_slider,
            win.inspector._saturation_slider,
            win.inspector._vignette_slider,
            win.inspector._reset_fx_btn,
            win.inspector._rgb_split_slider,
            win.inspector._glitch_slider,
            win.inspector._zoom_blur_slider,
            win.inspector._beat_sens_slider,
            win.inspector._beat_bass_check,
            win.inspector._beat_detect_btn,
            win.inspector._beat_clear_btn,
            win.inspector._beat_cancel_btn,
            win.timeline._beats_btn,
        ):
            assert w.focusPolicy() == Qt.FocusPolicy.NoFocus

        base_rgb = _grab_preview_rgb(win, app)

        # Drag Exposure, RGB Split, Zoom Blur, Glitch -> GLPreviewWidget framebuffer changes & glGetError() == 0
        win.inspector._exposure_slider.setValue(55)
        win.inspector._vignette_slider.setValue(60)
        win.inspector._rgb_split_slider.setValue(60)
        win.inspector._zoom_blur_slider.setValue(50)
        win.inspector._glitch_slider.setValue(50)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
        fx_rgb = _grab_preview_rgb(win, app)
        assert float(np.abs(fx_rgb - base_rgb).mean()) > 5.0

        glw = win.preview_panel.findChild(QOpenGLWidget)
        if glw is not None and not win.preview_panel.is_using_cpu_fallback:
            glw.makeCurrent()
            assert glw.context().functions().glGetError() == 0
            glw.doneCurrent()

        # Adjusting Color/FX sliders during live playback must NOT resync audio!
        win.preview_panel.play()
        resyncs = win.preview_panel._audio_player.resync_count
        win.inspector._exposure_slider.setValue(-40)
        win.inspector._rgb_split_slider.setValue(25)
        app.processEvents()
        assert win.preview_panel._audio_player.resync_count == resyncs
        win.preview_panel.pause()

        # Reset Color & Reset FX restore identity cleanly and are undoable
        win.inspector._reset_color_btn.click()
        win.inspector._reset_fx_btn.click()
        app.processEvents()
        assert win.project.tracks[0].clips[0].color_grade.is_identity is True
        assert win.project.tracks[0].clips[0].video_fx.is_identity is True
        win.undo_stack.undo()
        assert win.project.tracks[0].clips[0].video_fx.is_identity is False

        # Trigger Timeline Beats button -> auto-targets A1 clip, drops magenta beat markers, preserves manual marker
        undo_idx_before_beats = win.undo_stack.index()
        win.timeline._beats_btn.click()
        # Duplicate click while running is ignored cleanly (Safeguard #4)
        win.timeline._beats_btn.click()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            app.processEvents()
            if any(m.kind == "beat" for m in win.project.markers):
                break
            time.sleep(0.01)

        beat_markers = [m for m in win.project.markers if m.kind == "beat"]
        manual_markers = [m for m in win.project.markers if m.kind == "manual"]
        assert len(beat_markers) >= 4
        assert all(m.color == "#ec4899" for m in beat_markers)
        assert len(manual_markers) == 1 and manual_markers[0].id == manual_marker.id
        assert win.undo_stack.index() == undo_idx_before_beats + 1
        assert win.undo_stack.undoText() == "Detect audio beats"
        win.timeline._canvas.repaint()

        # Undo removes beat markers while keeping manual marker; Redo restores them
        win.undo_stack.undo()
        assert [m for m in win.project.markers if m.kind == "beat"] == []
        assert len([m for m in win.project.markers if m.kind == "manual"]) == 1
        win.undo_stack.redo()
        assert len([m for m in win.project.markers if m.kind == "beat"]) >= 4

        # Error guarding on corrupt/missing audio clip shows inline _beat_error_label (Safeguard #4)
        win.timeline.select_clip(a1_clip.id)
        app.processEvents()
        corrupt_clip = Clip(source_path=str(tmp_path / "missing_audio.wav"), timeline_start=0.0, duration=1.0, has_audio=True)
        assert win.inspector.start_beat_detection(corrupt_clip) is False
        assert win.inspector._beat_error_label.isVisible() is True
    finally:
        win.close()
        app.processEvents()


def test_m7_hand_cutout_modes_hand_tracking_ui_no_audio_resync_and_height_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make_color_clip,
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    import threading
    from layercut.ai import HandDetection, MatteProgress, matte_cache_path, write_grayscale_mp4
    from layercut.core.editing import add_callout, create_default_project
    from layercut.core.media_probe import probe_media
    from layercut.core.models import Clip, CutoutMode, HandAnchor, HandSide, TrackerMode

    app = _get_app()
    bg_path = make_color_clip("m7_bg.mp4", "#101828", duration=2.0, width=640, height=360)
    fg_path = make_color_clip("m7_fg.mp4", "#224466", duration=2.0, width=640, height=360)
    bg_info = probe_media(bg_path)
    fg_info = probe_media(fg_path)

    project = create_default_project(name="M7 UI Test", resolution=ResolutionPreset.HD_720P, fps=30)
    v1_clip = Clip(source_path=str(bg_path), timeline_start=0.0, duration=2.0, has_audio=True)
    v2_clip = Clip(source_path=str(fg_path), timeline_start=0.0, duration=2.0, blend_mode=BlendMode.NORMAL)
    project.tracks[0].clips.append(v1_clip)
    project.tracks[1].clips.append(v2_clip)
    callout = add_callout(
        project,
        text="Hand Pin",
        timeline_start=0.0,
        duration=2.0,
        offset_x=0.0,
        offset_y=0.0,
        style=CalloutStyle.PIN_BADGE,
        color="#f59e0b",
    )

    engine_runs = {"count": 0}

    class _MockHandCapableMatteEngine:
        @property
        def active_provider_label(self) -> str:
            return "GPU (DirectML)"

        def generate_matte(
            self,
            source_path,
            output_matte_path,
            *,
            media_info=None,
            cutout_mode=CutoutMode.BODY,
            hand_detector=None,
            on_progress=None,
            cancel_event=None,
        ):
            del source_path, media_info, hand_detector, cancel_event
            engine_runs["count"] += 1
            gray = np.zeros((360, 640), dtype=np.uint8)
            if CutoutMode(cutout_mode) is CutoutMode.HANDS_ONLY:
                gray[120:240, 260:380] = 255
            else:
                gray[60:300, 180:460] = 255
            out = write_grayscale_mp4(output_matte_path, [gray] * 15, fps=30.0)
            if on_progress is not None:
                on_progress(MatteProgress("inferring", 15, 15, 1.0, 60.0, 0.0, "GPU (DirectML)"))
            return out

    hand_mode_state = {"empty": False}
    worker_started = threading.Event()
    allow_finish = threading.Event()

    class _MockUiHandDetector:
        def __init__(self) -> None:
            self._t_idx = 0

        @property
        def active_provider_label(self) -> str:
            return "GPU (DirectML)"

        def reset(self) -> None:
            self._t_idx = 0

        def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
            del frame_rgb
            worker_started.set()
            allow_finish.wait(timeout=4.0)
            if hand_mode_state["empty"]:
                return []
            i = self._t_idx
            self._t_idx += 1
            cx = 160.0 + i * 10.0
            cy = 180.0
            rel = np.array(
                [
                    [0.0, 40.0], [-20.0, 26.0], [-34.0, 10.0], [-46.0, -6.0], [-56.0, -18.0],
                    [-22.0, -20.0], [-28.0, -46.0], [-32.0, -66.0], [-36.0, -86.0],
                    [-6.0, -26.0], [-6.0, -54.0], [-6.0, -76.0], [-6.0, -96.0],
                    [12.0, -22.0], [18.0, -48.0], [22.0, -68.0], [26.0, -86.0],
                    [28.0, -12.0], [38.0, -32.0], [46.0, -48.0], [52.0, -62.0],
                ],
                dtype=np.float32,
            )
            lm = rel + np.array([[cx, cy]], dtype=np.float32)
            return [HandDetection(lm, "right", 0.94, (cx - 60.0, cy - 100.0, cx + 60.0, cy + 50.0))]

    win = MainWindow()
    delivered_gens: list[int] = []
    win.preview_panel._worker.frameReady.connect(lambda g, *_args: delivered_gens.append(int(g)))
    try:
        # Guardrail #8: height budget and Animation Pins visible at 1280x720
        assert win.minimumSizeHint().height() <= 700
        win.resize(1280, 720)
        win.show()
        win.load_demo_result(project, [bg_info, fg_info])
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)

        win.timeline.select_clip(v2_clip.id)
        app.processEvents()
        vp = win.inspector._scroll_area.viewport()
        pin_btn = win.inspector._pin_add_btn
        assert 0 <= pin_btn.mapTo(vp, pin_btn.rect().topLeft()).y() < pin_btn.mapTo(vp, pin_btn.rect().bottomLeft()).y() <= vp.height()

        # Verify NoFocus + StrEnum .value marshaling on new M7 QComboBoxes/buttons
        for w in (
            win.inspector._cutout_mode_combo,
            win.inspector._tracker_kind_combo,
            win.inspector._hand_side_combo,
            win.inspector._hand_anchor_combo,
            win.inspector._hand_pick_btn,
        ):
            assert w.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert CutoutMode(str(win.inspector._cutout_mode_combo.currentData())) is CutoutMode.BODY
        assert TrackerMode(str(win.inspector._tracker_kind_combo.currentData())) is TrackerMode.OBJECT_CSRT
        assert HandSide(str(win.inspector._hand_side_combo.currentData())) is HandSide.AUTO
        assert HandAnchor(str(win.inspector._hand_anchor_combo.currentData())) is HandAnchor.INDEX_TIP

        # Clean cache paths
        bph_cache = matte_cache_path(v2_clip.source_path, rotation=fg_info.rotation, cutout_mode=CutoutMode.BODY_PLUS_HANDS, is_image=False)
        ho_cache = matte_cache_path(v2_clip.source_path, rotation=fg_info.rotation, cutout_mode=CutoutMode.HANDS_ONLY, is_image=False)
        bph_cache.unlink(missing_ok=True)
        ho_cache.unlink(missing_ok=True)

        win.inspector.set_matte_engine_factory(_MockHandCapableMatteEngine)
        win.inspector.set_hand_detector_factory(_MockUiHandDetector)

        # Generate Body + Hands matte
        bph_idx = win.inspector._cutout_mode_combo.findData(CutoutMode.BODY_PLUS_HANDS.value)
        assert bph_idx >= 0
        win.inspector._cutout_mode_combo.setCurrentIndex(bph_idx)
        app.processEvents()
        win.inspector._ai_generate_btn.click()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            app.processEvents()
            if win.project.tracks[1].clips[0].cutout.enabled and win.project.tracks[1].clips[0].cutout.matte_path == str(bph_cache):
                break
            time.sleep(0.01)
        assert win.project.tracks[1].clips[0].cutout.mode is CutoutMode.BODY_PLUS_HANDS
        assert win.project.tracks[1].clips[0].cutout.matte_path == str(bph_cache)
        assert engine_runs["count"] == 1

        # Safeguard #2: Switch to uncached Hands Only -> clears matte_path & disables cutout honestly!
        ho_idx = win.inspector._cutout_mode_combo.findData(CutoutMode.HANDS_ONLY.value)
        assert ho_idx >= 0
        win.inspector._cutout_mode_combo.setCurrentIndex(ho_idx)
        app.processEvents()
        live_v2 = win.project.tracks[1].clips[0]
        assert live_v2.cutout.mode is CutoutMode.HANDS_ONLY
        assert live_v2.cutout.matte_path == ""
        assert live_v2.cutout.enabled is False
        assert win.inspector._ai_hint_label.isVisible() is True

        # Generate Hands Only matte -> runs engine once for Hands Only
        win.inspector._ai_generate_btn.click()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            app.processEvents()
            if win.project.tracks[1].clips[0].cutout.enabled and win.project.tracks[1].clips[0].cutout.matte_path == str(ho_cache):
                break
            time.sleep(0.01)
        assert engine_runs["count"] == 2
        assert win.project.tracks[1].clips[0].cutout.matte_path == str(ho_cache)

        # Switch back to Body + Hands -> instant cache hit with ZERO extra engine runs!
        win.inspector._cutout_mode_combo.setCurrentIndex(bph_idx)
        app.processEvents()
        assert win.project.tracks[1].clips[0].cutout.matte_path == str(bph_cache)
        assert win.project.tracks[1].clips[0].cutout.enabled is True
        assert engine_runs["count"] == 2

        # Select Callout, switch Tracker Mode to Hand Landmark (AI), and trigger 1-click Track Hand during live playback!
        win.timeline.select_callout(callout.id)
        app.processEvents()
        hand_trk_idx = win.inspector._tracker_kind_combo.findData(TrackerMode.HAND_LANDMARK.value)
        assert hand_trk_idx >= 0
        win.inspector._tracker_kind_combo.setCurrentIndex(hand_trk_idx)
        app.processEvents()
        assert win.inspector._hand_track_opts_widget.isVisible() is True
        assert win.inspector._hand_pick_btn.isVisible() is True
        assert "Track Hand" in win.inspector._track_pick_btn.text()

        win.preview_panel.play()
        resyncs_before = win.preview_panel._audio_player.resync_count
        undo_before = win.undo_stack.count()

        win.inspector._track_pick_btn.click()
        assert worker_started.wait(timeout=3.0)
        # Switch selection to V1 mid-flight -> target-ID safety must still write onto Callout!
        win.timeline.select_clip(v1_clip.id)
        app.processEvents()
        allow_finish.set()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            app.processEvents()
            if len(win.project.callouts[0].keyframes) >= 2:
                break
            time.sleep(0.01)

        assert len(win.project.callouts[0].keyframes) >= 2
        assert win.project.tracks[0].clips[0].keyframes == []
        assert win.undo_stack.count() == undo_before + 1
        assert win.preview_panel._audio_player.resync_count == resyncs_before
        win.preview_panel.pause()

        # Safeguard #4: Zero-hand clip displays inline _track_error_label without pushing empty undo keyframes
        win.timeline.select_callout(callout.id)
        app.processEvents()
        hand_mode_state["empty"] = True
        undo_before_empty = win.undo_stack.count()
        win.inspector._track_pick_btn.click()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            app.processEvents()
            if win.inspector._track_error_label.isVisible():
                break
            time.sleep(0.01)
        assert win.inspector._track_error_label.isVisible() is True
        assert "no matching hand" in win.inspector._track_error_label.text().lower()
        assert win.undo_stack.count() == undo_before_empty

        # --- Milestone 8 UI & Safeguard #1-#3 checks ---
        # Rule #8: window minimumSizeHint height must stay <= 700 with Speed & 10-param ColorGrade cards
        assert win.minimumSizeHint().height() <= 700

        # Select V1 clip and test Speed (0.5x), SmoothSlowMo StrEnum marshaling (Rule #6), Reverse, & 6 new ColorGrade controls
        win.timeline.select_clip(v1_clip.id)
        app.processEvents()
        called_retimed: list[tuple[str, float, bool]] = []
        block_worker = threading.Event()
        worker_entered = threading.Event()

        def _fake_retimed_gen(source_path, clip_obj, *, media_info=None, fps=30, cancel_event=None, **_kw):
            called_retimed.append((clip_obj.id, clip_obj.speed, clip_obj.reversed))
            worker_entered.set()
            # Keep thread active briefly until cancelled on rapid toggle or shutdown
            for _ in range(50):
                if cancel_event is not None and cancel_event.is_set():
                    from layercut.preview.proxy_generator import ProxyCancelledError
                    raise ProxyCancelledError("cancelled")
                if block_worker.is_set():
                    break
                time.sleep(0.01)
            from layercut.preview.proxy_decoder import make_retimed_preview_key
            k = make_retimed_preview_key(clip_obj, fps=fps, is_image=False)
            assert k is not None
            return k, bg_path

        win.inspector.set_retimed_preview_factory(_fake_retimed_gen)
        undo_before_m8 = win.undo_stack.count()
        win.inspector._speed_spin.setValue(0.5)
        app.processEvents()
        assert v1_clip.speed == pytest.approx(0.5)
        assert win.inspector._smooth_combo.isEnabled() is True

        opt_idx = win.inspector._smooth_combo.findData("optical_flow")
        assert opt_idx >= 0
        win.inspector._smooth_combo.setCurrentIndex(opt_idx)
        app.processEvents()
        from layercut.core.models import SmoothSlowMoMode
        assert v1_clip.smooth_slow_mo is SmoothSlowMoMode.OPTICAL_FLOW

        win.inspector._reverse_check.setChecked(True)
        app.processEvents()
        assert v1_clip.reversed is True
        assert "REV" in win.inspector._speed_badge.text()

        # Expanded ColorGrade controls update model cleanly
        win.inspector._brightness_slider.setValue(20)
        win.inspector._temperature_slider.setValue(-30)
        win.inspector._tint_slider.setValue(15)
        win.inspector._highlights_slider.setValue(-25)
        win.inspector._shadows_slider.setValue(35)
        win.inspector._sharpness_slider.setValue(40)
        app.processEvents()
        assert v1_clip.color_grade.brightness == pytest.approx(0.20)
        assert v1_clip.color_grade.temperature == pytest.approx(-0.30)
        assert v1_clip.color_grade.tint == pytest.approx(0.15)
        assert v1_clip.color_grade.highlights == pytest.approx(-0.25)
        assert v1_clip.color_grade.shadows == pytest.approx(0.35)
        assert v1_clip.color_grade.sharpness == pytest.approx(0.40)
        assert win.undo_stack.count() > undo_before_m8

        # Pump Qt event loop briefly for the 150ms debounced retimed preview worker to start
        deadline_w = time.monotonic() + 2.0
        while time.monotonic() < deadline_w and not worker_entered.is_set():
            app.processEvents()
            time.sleep(0.01)
        assert worker_entered.is_set()
        block_worker.set()
        if win.inspector._retimed_worker is not None:
            win.inspector._retimed_worker.wait(2000)
        app.processEvents()

        # Safeguard #1: focused QLineEdit / QSpinBox preserves Ctrl+C / Ctrl+V without copying timeline clip
        from PySide6.QtCore import QEvent
        from PySide6.QtGui import QKeyEvent

        win.timeline.select_callout(callout.id)
        app.processEvents()
        le = win.inspector._callout_text_edit
        le.setFocus()
        le.setPlainText("FocusText")
        app.processEvents()
        prev_clipboard_kind = win.timeline._clipboard_kind
        # Invoke &Edit Copy/Paste handlers while QPlainTextEdit has focus -> copies/pastes text, NOT timeline callout!
        assert win._focused_editable_widget() is le
        copy_log: list[str] = []
        paste_log: list[int] = []
        orig_copy = le.copy
        orig_paste = le.paste

        def _wrapped_copy() -> None:
            copy_log.append(le.textCursor().selectedText())
            orig_copy()

        def _wrapped_paste() -> None:
            paste_log.append(1)
            orig_paste()

        le.copy = _wrapped_copy  # type: ignore[method-assign]
        le.paste = _wrapped_paste  # type: ignore[method-assign]
        try:
            le.setFocus()
            le.selectAll()
            win._on_edit_copy_triggered()
            app.processEvents()
            assert copy_log == ["FocusText"]
            assert win.timeline._clipboard_kind == prev_clipboard_kind

            le.setPlainText("")
            win._on_edit_paste_triggered()
            app.processEvents()
            assert paste_log == [1]
            assert win.timeline._clipboard_kind == prev_clipboard_kind
            if app.clipboard().text() == "FocusText":
                assert le.toPlainText() == "FocusText"
        finally:
            le.copy = orig_copy  # type: ignore[method-assign]
            le.paste = orig_paste  # type: ignore[method-assign]

        # Focused QPlainTextEdit + Ctrl+C / Ctrl+V KeyPress event must NOT be consumed by MainWindow.eventFilter
        le.setPlainText("FocusText")
        le.selectAll()
        ev_copy = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        ev_paste = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
        assert win.eventFilter(le, ev_copy) is False
        assert win.eventFilter(le, ev_paste) is False
        assert win.timeline._clipboard_kind == prev_clipboard_kind
        le.clearFocus()

        # Focused QDoubleSpinBox also bypasses timeline Ctrl+C/V/D shortcuts
        win.timeline.select_clip(v1_clip.id)
        app.processEvents()
        win.inspector._speed_spin.setFocus()
        app.processEvents()
        assert win._focused_editable_widget() is win.inspector._speed_spin
        ev_spin_copy = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        assert win.eventFilter(win.inspector._speed_spin, ev_spin_copy) is False
        win.inspector._speed_spin.clearFocus()

        # Unfocused timeline Ctrl+C, Ctrl+V, Ctrl+D & Track duplicate work with Undo/Redo
        win.timeline.select_clip(v1_clip.id)
        app.processEvents()
        v1_count_before = len(win.project.tracks[0].clips)
        assert win.timeline.copy_selected() is True
        assert win.timeline.duplicate_selected() is True
        app.processEvents()
        assert len(win.project.tracks[0].clips) == v1_count_before + 1
        win.undo_stack.undo()
        app.processEvents()
        assert len(win.project.tracks[0].clips) == v1_count_before

        # Safeguard #2: still-image clip disables Speed, Reverse, & Smooth Slow-Mo UI controls
        from PySide6.QtGui import QImage
        png_path = tmp_path / "still_guard.png"
        img = QImage(64, 64, QImage.Format.Format_RGBA8888)
        img.fill(Qt.GlobalColor.darkCyan)
        assert img.save(str(png_path), "PNG")
        still_clip = Clip(id="still-m8", source_path=str(png_path), timeline_start=12.0, duration=2.0)
        win.project.tracks[0].clips.append(still_clip)
        win.media_bin.import_paths([str(png_path)])
        win._sync_all_views(select_clip_id="still-m8")
        app.processEvents()
        assert win.inspector._speed_slider.isEnabled() is False
        assert win.inspector._reverse_check.isEnabled() is False
        assert win.inspector._smooth_combo.isEnabled() is False
        assert "Image" in win.inspector._speed_badge.text()
    finally:
        win.close()
        app.processEvents()
        for p in (locals().get("bph_cache"), locals().get("ho_cache")):
            if p is not None:
                p.unlink(missing_ok=True)


def test_add_text_multiline_typography_shortcuts_gl_audio_and_undo(
    make_color_clip,
    tmp_path: Path,
) -> None:
    app = _get_app()
    src_mp4 = make_color_clip("text_ui_base.mp4", "#1e293b", duration=2.5, width=1280, height=720)
    proj, media_list, demo_dir = build_demo_project(tmp_path / "demo_text")
    del media_list, demo_dir

    # Use synthetic clip on V1 so playback has duration and GL frames
    proj.tracks[0].clips = proj.tracks[0].clips[:1]
    proj.callouts.clear()
    _ = src_mp4

    win = MainWindow()
    delivered_gens: list[int] = []
    win.preview_panel._worker.frameReady.connect(lambda g, *_args: delivered_gens.append(int(g)))
    try:
        win.resize(1280, 720)
        win._project = proj
        win._sync_all_views(select_clip_id=None)
        win.show()
        app.processEvents()

        # Rule #8: height budget at 1280x720 even with full typography Inspector
        assert win.minimumSizeHint().height() <= 700
        add_btn = win.preview_panel._add_text_btn
        assert add_btn.focusPolicy() == Qt.FocusPolicy.NoFocus

        win.timeline.set_playhead(0.4, emit_signal=True)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
        before_rgb = _grab_preview_rgb(win, app)

        # 1. Click "T Add Text (T)" -> drops centered TEXT_OUTLINE and selects all text in QPlainTextEdit
        add_btn.click()
        app.processEvents()
        assert len(win.project.callouts) == 1
        callout = win.project.callouts[0]
        assert callout.style is CalloutStyle.TEXT_OUTLINE
        assert callout.text == "Your Text"
        assert callout.font_size == 56
        assert callout.stroke_width == 6
        assert callout.timeline_start == pytest.approx(0.4)
        assert win.timeline.selected_callout_id == callout.id

        editor = win.inspector._callout_text_edit
        assert editor.hasFocus() is True
        assert editor.textCursor().selectedText() == "Your Text"
        assert win.minimumSizeHint().height() <= 700

        # 2. Safeguard: Space, Enter, Backspace, Delete, T, P, K, S, M, Ctrl+C/V/D never hijacked inside QPlainTextEdit
        for k in (
            Qt.Key.Key_Space,
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
            Qt.Key.Key_Backspace,
            Qt.Key.Key_Delete,
            Qt.Key.Key_T,
            Qt.Key.Key_P,
            Qt.Key.Key_K,
            Qt.Key.Key_S,
            Qt.Key.Key_M,
        ):
            ev = QKeyEvent(QEvent.Type.KeyPress, k, Qt.KeyboardModifier.NoModifier)
            assert win.eventFilter(editor, ev) is False
        for ck in (Qt.Key.Key_C, Qt.Key.Key_V, Qt.Key.Key_D):
            ev = QKeyEvent(QEvent.Type.KeyPress, ck, Qt.KeyboardModifier.ControlModifier)
            assert win.eventFilter(editor, ev) is False

        # Type real multi-line text using Space, Return, and Backspace
        QTest.keyClicks(editor, "Hello World")
        QTest.keyClick(editor, Qt.Key.Key_Return)
        QTest.keyClicks(editor, "Line 2x")
        QTest.keyClick(editor, Qt.Key.Key_Backspace)
        app.processEvents()

        assert callout.text == "Hello World\nLine 2"
        assert win.preview_panel.is_playing is False
        assert win.preview_panel.is_callout_drop_armed is False
        assert len(win.project.callouts) == 1

        # 3. Switch font family, italic, alignment, and style preset -> updates GL framebuffer with glGetError() == 0
        font_combo = win.inspector._callout_font_combo
        imp_idx = font_combo.findData("Impact")
        if imp_idx < 0:
            imp_idx = font_combo.findData("Georgia")
        if imp_idx >= 0:
            font_combo.setCurrentIndex(imp_idx)
        win.inspector._callout_italic_btn.click()
        win.inspector._callout_align_btns[TextAlign.LEFT].click()
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
        outlined_rgb = _grab_preview_rgb(win, app)

        cw, ch = win.project.resolution.dimensions
        fh, fw = outlined_rgb.shape[:2]
        cx0, cy0 = canvas_to_widget(cw * 0.5 - 160.0, ch * 0.5 - 80.0, fw, fh, cw, ch)
        cx1, cy1 = canvas_to_widget(cw * 0.5 + 160.0, ch * 0.5 + 80.0, fw, fh, cw, ch)
        delta = float(
            np.abs(
                outlined_rgb[int(cy0) : int(cy1), int(cx0) : int(cx1)]
                - before_rgb[int(cy0) : int(cy1), int(cx0) : int(cx1)]
            ).mean()
        )
        assert delta > 10.0

        # Apply Neon Title preset -> updates GL preview cleanly
        win.inspector._callout_preset_btns[TextPreset.NEON_TITLE].click()
        app.processEvents()
        assert callout.style is CalloutStyle.TEXT_NEON
        assert win.inspector._callout_bg_opacity_slider.isEnabled() is False
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)
        neon_rgb = _grab_preview_rgb(win, app)
        neon_delta = float(
            np.abs(
                neon_rgb[int(cy0) : int(cy1), int(cx0) : int(cx1)]
                - outlined_rgb[int(cy0) : int(cy1), int(cx0) : int(cx1)]
            ).mean()
        )
        assert neon_delta > 4.0

        # Switch to TEXT_BOX -> Box Opacity enables cleanly
        box_idx = win.inspector._callout_style_combo.findData(CalloutStyle.TEXT_BOX.value)
        assert box_idx >= 0
        win.inspector._callout_style_combo.setCurrentIndex(box_idx)
        app.processEvents()
        assert win.inspector._callout_bg_opacity_slider.isEnabled() is True

        from PySide6.QtOpenGLWidgets import QOpenGLWidget

        glw = win.preview_panel.findChild(QOpenGLWidget)
        if glw is not None and glw.context() is not None:
            glw.makeCurrent()
            assert glw.context().functions().glGetError() == 0
            glw.doneCurrent()

        # 4. Rule #3 & #6: missing font keeps raw family string in itemData without " (missing)"
        callout.font_family = "MissingTestFontXYZ"
        win.inspector.set_callout(win.project, callout, playhead_sec=0.4)
        assert win.inspector._callout_font_combo.currentText() == "MissingTestFontXYZ (missing)"
        assert win.inspector._callout_font_combo.currentData() == "MissingTestFontXYZ"
        assert callout.to_dict()["font_family"] == "MissingTestFontXYZ"

        # 5. Live typography tweaks during playback trigger ZERO audio resyncs
        win.preview_panel.play()
        app.processEvents()
        resyncs_before = win.preview_panel._audio_player.resync_count
        win.inspector._callout_preset_btns[TextPreset.VIRAL_BOLD].click()
        win.inspector._callout_stroke_spin.setValue(10)
        win.inspector._callout_letter_spacing_spin.setValue(4.0)
        app.processEvents()
        assert win.preview_panel._audio_player.resync_count == resyncs_before
        win.preview_panel.pause()
        app.processEvents()

        # 6. Undo removes text overlay cleanly; unfocused 'T' shortcut adds a new text overlay
        editor.clearFocus()
        app.processEvents()
        while win.undo_stack.canUndo():
            win.undo_stack.undo()
        app.processEvents()
        assert len(win.project.callouts) == 0

        ev_t = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_T, Qt.KeyboardModifier.NoModifier)
        assert win.eventFilter(win, ev_t) is True
        app.processEvents()
        assert len(win.project.callouts) == 1
        assert win.project.callouts[0].style is CalloutStyle.TEXT_OUTLINE
    finally:
        win.close()
        app.processEvents()


def test_rotation_and_callout_color_pin_controls_ui_smoke(tmp_path: Path) -> None:
    app = _get_app()
    project, media_list, _demo_dir = build_demo_project(tmp_path / "demo_rot_pins")

    win = MainWindow()
    try:
        win.resize(1280, 720)
        win.show()
        win.load_demo_result(project, media_list)
        app.processEvents()

        # Rule #8: 1280x720 window height budget preserved
        assert win.minimumSizeHint().height() <= 700
        assert "position, size, rotation & opacity" in win.inspector._pins_title_label.text().lower()

        # Clip Inspector rotation controls
        v1_clip = win.project.tracks[0].clips[0]
        win.timeline.select_clip(v1_clip.id)
        win.timeline.set_playhead(0.2, emit_signal=True)
        app.processEvents()
        win.inspector._rot_p90_btn.click()
        app.processEvents()
        assert v1_clip.transform.rotation_deg == pytest.approx(90.0)
        win.inspector._rotation_spin.setValue(35.0)
        app.processEvents()
        assert v1_clip.transform.rotation_deg == pytest.approx(35.0)

        # Add a text/callout at playhead via 'T' shortcut and test Add Pin (K) + Callout Pins card
        ev_t = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_T, Qt.KeyboardModifier.NoModifier)
        assert win.eventFilter(win, ev_t) is True
        app.processEvents()
        callout = win.project.callouts[-1]
        assert win.inspector._callout_pins_card.isVisible() is True
        assert win.timeline._add_pin_btn.isEnabled() is True

        # Pressing K pins selected active callout at t=0.2s
        win.preview_panel.setFocus()
        ev_k = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_K, Qt.KeyboardModifier.NoModifier)
        assert win.eventFilter(win, ev_k) is True
        app.processEvents()
        assert len(callout.keyframes) == 1
        assert callout.keyframes[0].text_color == "#ffffff"

        # Scrub to t=1.2s and pick a second Text Color -> auto-creates Pin 2!
        win.timeline.set_playhead(1.2, emit_signal=True)
        app.processEvents()
        win.inspector._callout_text_color_btns[1].click()
        app.processEvents()
        assert len(callout.keyframes) == 2
        assert callout.keyframes[1].text_color != "#ffffff"
        assert "on pin 2/2" in win.inspector._callout_pin_count_label.text().lower()

        # Rotate callout via quick +90 deg button -> updates Pin 2 rotation_deg
        win.inspector._callout_rot_p90_btn.click()
        app.processEvents()
        assert callout.keyframes[1].rotation_deg == pytest.approx(90.0)

        # Scrub to midpoint t=0.7s -> swatch updates to interpolated RGB color & Interpolating badge
        win.timeline.set_playhead(0.7, emit_signal=True)
        app.processEvents()
        assert "interpolating" in win.inspector._callout_pin_count_label.text().lower()
        mid_color = win.inspector._callout_text_color_swatch.styleSheet()
        assert "background-color:" in mid_color
    finally:
        win.close()
        app.processEvents()


def test_visible_rotation_handle_fullframe_callout_and_passthrough_drag_ui(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from layercut.preview.viewport_math import (
        ROTATION_HANDLE_STEM_PX,
        compute_visible_rotation_handle_points,
    )

    app = _get_app()
    project, media_list, _demo_dir = build_demo_project(tmp_path / "demo_rot_ux")

    win = MainWindow()
    delivered_gens: list[int] = []
    win.preview_panel._worker.frameReady.connect(lambda g, *_args: delivered_gens.append(int(g)))
    try:
        win.resize(1280, 720)
        win.show()
        win.load_demo_result(project, media_list)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)

        overlay = win.preview_panel.overlay
        v1_clip = win.project.tracks[0].clips[0]
        v2_clip = win.project.tracks[1].clips[0]

        # 1. Select full-frame V1 (scale=1.0) and make V2 also 1.0 full-frame (opaque/blanketing)
        v2_clip.transform.scale = 1.0
        win.timeline.select_clip(v1_clip.id)
        app.processEvents()
        _wait_for_gen(win, app, delivered_gens, win.preview_panel._generation_id)

        active = overlay._active_selected_clip_widget_rect()
        assert active is not None
        _tc, (hx, hy) = compute_visible_rotation_handle_points(
            active[1],
            0.0,
            float(overlay.width()),
            float(overlay.height()),
            stem_px=ROTATION_HANDLE_STEM_PX,
        )
        assert 12.0 <= hx <= overlay.width() - 12.0
        assert 12.0 <= hy <= overlay.height() - 12.0

        # Ensure live transform drag uses refresh_live_transforms (does NOT bump _generation_id
        # or call expensive _rebuild_font_combo)
        rebuild_calls = 0
        orig_rebuild = win.inspector._rebuild_font_combo

        def _counting_rebuild(*args, **kwargs):
            nonlocal rebuild_calls
            rebuild_calls += 1
            return orig_rebuild(*args, **kwargs)

        monkeypatch.setattr(win.inspector, "_rebuild_font_combo", _counting_rebuild)

        gen_before = win.preview_panel._generation_id
        center_wx, center_wy = active[1].center_x, active[1].center_y
        _send_overlay_mouse(overlay, QEvent.Type.MouseButtonPress, QPointF(hx, hy))
        assert overlay._drag_mode == "rotate"
        # Drag 90 degrees clockwise from handle position around center
        dx0 = hx - center_wx
        dy0 = hy - center_wy
        p_rot = QPointF(center_wx - dy0, center_wy + dx0)
        _send_overlay_mouse(overlay, QEvent.Type.MouseMove, p_rot)
        # Moving through exact center dead-zone must NOT spike rotation
        _send_overlay_mouse(overlay, QEvent.Type.MouseMove, QPointF(center_wx + 1.0, center_wy + 1.0))
        assert abs(v1_clip.transform.rotation_deg - 90.0) < 10.0
        _send_overlay_mouse(overlay, QEvent.Type.MouseButtonRelease, p_rot, buttons=Qt.MouseButton.NoButton)
        app.processEvents()
        assert win.inspector._rotation_spin.value() == pytest.approx(v1_clip.transform.rotation_deg, abs=0.2)
        assert rebuild_calls == 0
        assert win.preview_panel._generation_id == gen_before

        # 2. Moving already-selected full-frame V1 behind full-frame V2 must move V1 (no selection steal!)
        win.timeline.select_clip(v1_clip.id)
        app.processEvents()
        _send_overlay_mouse(overlay, QEvent.Type.MouseButtonPress, QPointF(center_wx, center_wy))
        assert overlay._drag_mode == "move"
        assert win.timeline.selected_clip_id == v1_clip.id
        _send_overlay_mouse(overlay, QEvent.Type.MouseMove, QPointF(center_wx + 50.0, center_wy + 20.0))
        _send_overlay_mouse(
            overlay,
            QEvent.Type.MouseButtonRelease,
            QPointF(center_wx + 50.0, center_wy + 20.0),
            buttons=Qt.MouseButton.NoButton,
        )
        app.processEvents()
        assert v1_clip.transform.offset_x > 20.0

        # 3. Add a small text callout at top edge, drag interior to move (not scale!), and rotate via handle
        ev_t = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_T, Qt.KeyboardModifier.NoModifier)
        assert win.eventFilter(win, ev_t) is True
        app.processEvents()
        callout = win.project.callouts[-1]
        callout.font_size = 20
        callout.offset_y = -320.0
        win.inspector.set_callout(win.project, callout, playhead_sec=win.timeline.playhead_seconds)
        app.processEvents()

        co_active = overlay._active_selected_callout()
        assert co_active is not None
        co_wrect = co_active[2]
        start_scale = callout.scale
        _send_overlay_mouse(
            overlay,
            QEvent.Type.MouseButtonPress,
            QPointF(co_wrect.center_x + 4.0, co_wrect.center_y),
        )
        assert overlay._drag_mode == "callout_move"
        _send_overlay_mouse(
            overlay,
            QEvent.Type.MouseMove,
            QPointF(co_wrect.center_x + 34.0, co_wrect.center_y + 20.0),
        )
        _send_overlay_mouse(
            overlay,
            QEvent.Type.MouseButtonRelease,
            QPointF(co_wrect.center_x + 34.0, co_wrect.center_y + 20.0),
            buttons=Qt.MouseButton.NoButton,
        )
        app.processEvents()
        assert callout.scale == pytest.approx(start_scale)
        assert callout.offset_x > 10.0

        co_active2 = overlay._active_selected_callout()
        assert co_active2 is not None
        _ca, (chx, chy) = compute_visible_rotation_handle_points(
            co_active2[2],
            0.0,
            float(overlay.width()),
            float(overlay.height()),
            stem_px=ROTATION_HANDLE_STEM_PX,
        )
        _send_overlay_mouse(overlay, QEvent.Type.MouseButtonPress, QPointF(chx, chy))
        assert overlay._drag_mode == "callout_rotate"
        _send_overlay_mouse(
            overlay,
            QEvent.Type.MouseMove,
            QPointF(co_active2[2].center_x + 40.0, co_active2[2].center_y),
        )
        _send_overlay_mouse(
            overlay,
            QEvent.Type.MouseButtonRelease,
            QPointF(co_active2[2].center_x + 40.0, co_active2[2].center_y),
            buttons=Qt.MouseButton.NoButton,
        )
        app.processEvents()
        assert abs(callout.rotation_deg) > 10.0
    finally:
        win.close()
        app.processEvents()
