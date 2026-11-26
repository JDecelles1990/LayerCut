"""Qt UI smoke tests covering demo project, split/undo/redo, focus policy, and async probe."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from layercut.core.editing import compute_fill_frame_scale
from layercut.core.models import BlendMode, ResolutionPreset, TrackKind
from layercut.main import configure_default_surface_format
from layercut.ui.demo_project import build_demo_project
from layercut.ui.export_dialog import ExportDialog
from layercut.ui.main_window import MainWindow


def _get_app() -> QApplication:
    configure_default_surface_format()
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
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
