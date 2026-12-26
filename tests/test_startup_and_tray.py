"""Tests for Windows startup registration, tray icon behavior, single-instance IPC, and hotkey."""

from __future__ import annotations

import ctypes
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QSystemTrayIcon

from layercut.main import configure_default_surface_format, parse_args
from layercut.startup import (
    build_startup_command,
    get_startup_command,
    is_startup_enabled,
    set_startup_enabled,
)
from layercut.ui.desktop_integration import (
    HOTKEY_LABEL,
    MOD_CONTROL,
    MOD_NOREPEAT,
    MOD_WIN,
    WM_HOTKEY,
    GlobalHotkeyManager,
    SingleInstanceBridge,
    build_app_icon,
    notify_existing_instance,
)
from layercut.ui.main_window import MainWindow
from layercut.ui.theme import DARK_STYLESHEET


def _get_app() -> QApplication:
    configure_default_surface_format()
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    if DARK_STYLESHEET not in app.styleSheet():
        app.setStyleSheet(DARK_STYLESHEET)
    return app


def test_parse_args_tray_flag() -> None:
    assert parse_args([]).tray is False
    args = parse_args(["--tray"])
    assert args.tray is True


def test_build_startup_command_dev_and_frozen(tmp_path: Path) -> None:
    py_exe = tmp_path / "python.exe"
    pyw_exe = tmp_path / "pythonw.exe"
    py_exe.write_bytes(b"")
    pyw_exe.write_bytes(b"")

    cmd_dev = build_startup_command(executable=py_exe, frozen=False, tray=True)
    if sys.platform == "win32":
        assert cmd_dev == f'"{pyw_exe.resolve()}" -m layercut --tray'
    else:
        assert cmd_dev == f'"{py_exe.resolve()}" -m layercut --tray'

    cmd_no_tray = build_startup_command(executable=py_exe, frozen=False, tray=False)
    assert "--tray" not in cmd_no_tray
    assert "-m layercut" in cmd_no_tray

    frozen_exe = tmp_path / "LayerCut.exe"
    frozen_exe.write_bytes(b"")
    cmd_frozen = build_startup_command(executable=frozen_exe, frozen=True, tray=True)
    assert cmd_frozen == f'"{frozen_exe.resolve()}" --tray'


@pytest.mark.skipif(sys.platform != "win32", reason="Windows registry test")
def test_startup_registry_round_trip_isolated_key() -> None:
    import winreg

    test_key = rf"Software\LayerCutTests\{uuid.uuid4().hex}"
    test_cmd = r'"C:\Example\pythonw.exe" -m layercut --tray'
    try:
        assert is_startup_enabled(run_key_path=test_key) is False
        assert get_startup_command(run_key_path=test_key) is None

        assert set_startup_enabled(True, command=test_cmd, run_key_path=test_key) is True
        assert is_startup_enabled(run_key_path=test_key) is True
        assert get_startup_command(run_key_path=test_key) == test_cmd

        assert set_startup_enabled(False, run_key_path=test_key) is False
        assert is_startup_enabled(run_key_path=test_key) is False
        assert get_startup_command(run_key_path=test_key) is None

        # Disabling again when already absent must be idempotent.
        assert set_startup_enabled(False, run_key_path=test_key) is False
    finally:
        for subkey in (test_key, r"Software\LayerCutTests"):
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, subkey)
            except OSError:
                pass


def test_app_icon_has_expected_sizes() -> None:
    _get_app()
    icon = build_app_icon()
    assert not icon.isNull()
    sizes = {(s.width(), s.height()) for s in icon.availableSizes()}
    assert (16, 16) in sizes
    assert (32, 32) in sizes
    assert (256, 256) in sizes


def test_single_instance_bridge_delivers_payload() -> None:
    app = _get_app()
    server_name = f"LayerCut_Test_{uuid.uuid4().hex}"
    bridge = SingleInstanceBridge()
    received: list[dict[str, object]] = []
    bridge.activationRequested.connect(received.append)

    try:
        assert notify_existing_instance({"action": "show"}, server_name=server_name, timeout_ms=100) is False
        assert bridge.start_listening(server_name=server_name) is True

        payload = {"action": "show", "project": "demo.lcut.json", "demo": False}
        sent_result: list[bool] = []

        def _send_from_client() -> None:
            sent_result.append(notify_existing_instance(payload, server_name=server_name))

        sender = threading.Thread(target=_send_from_client, daemon=True)
        sender.start()

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and (sender.is_alive() or not received):
            app.processEvents()
            time.sleep(0.01)

        sender.join(timeout=1.0)
        assert sent_result == [True]
        assert received == [payload]
    finally:
        bridge.close()
        app.processEvents()

    assert notify_existing_instance({"action": "noop"}, server_name=server_name, timeout_ms=100) is False


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 RegisterHotKey test")
def test_global_hotkey_manager_dispatches_wm_hotkey() -> None:
    app = _get_app()
    vk_f19 = 0x82  # Avoid colliding with live Ctrl+Win+F8 during test runs.
    manager = GlobalHotkeyManager(
        hotkey_id=0x5454,
        modifiers=MOD_CONTROL | MOD_WIN | MOD_NOREPEAT,
        virtual_key=vk_f19,
    )
    hits: list[int] = []
    manager.activated.connect(lambda: hits.append(1), Qt.ConnectionType.QueuedConnection)

    assert manager.register() is True
    try:
        assert manager.is_registered is True
        assert manager.last_error == 0
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        tid = ctypes.windll.kernel32.GetCurrentThreadId()

        # Non-matching hotkey ID must be ignored.
        user32.PostThreadMessageW(tid, WM_HOTKEY, 0x9999, 0)
        # Matching hotkey ID must trigger activated signal.
        user32.PostThreadMessageW(tid, WM_HOTKEY, 0x5454, 0)

        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not hits:
            app.processEvents()
            time.sleep(0.01)

        assert hits == [1]
    finally:
        manager.unregister()
        app.processEvents()
    assert manager.is_registered is False


def test_main_window_tray_hide_show_and_clean_quit() -> None:
    app = _get_app()
    win = MainWindow(minimize_to_tray=True)
    cleaned: list[str] = []
    win.add_shutdown_hook(lambda: cleaned.append("hook"))

    prev_quit_on_last = app.quitOnLastWindowClosed()
    app.setQuitOnLastWindowClosed(False)
    try:
        assert win.minimumSizeHint().height() <= 700
        tray = win.install_tray_icon(hotkey_registered=True, hotkey_label=HOTKEY_LABEL)
        assert isinstance(tray, QSystemTrayIcon)
        assert HOTKEY_LABEL in tray.toolTip()
        menu = tray.contextMenu()
        assert menu is not None
        labels = [act.text() for act in menu.actions() if act.text()]
        assert f"Show LayerCut ({HOTKEY_LABEL})" in labels
        assert "Start at Windows Startup" in labels
        assert "Quit LayerCut" in labels

        win.show()
        app.processEvents()
        assert win.isVisible() is True

        # If a system tray is present, close() hides to tray rather than shutting down.
        if QSystemTrayIcon.isSystemTrayAvailable() and tray.isVisible():
            win.close()
            app.processEvents()
            assert win.isVisible() is False
            assert cleaned == []
            assert win.tray_icon is not None

            win.show_and_activate()
            app.processEvents()
            assert win.isVisible() is True

        # True exit via prepare_for_quit() + close() runs shutdown hooks exactly once.
        win.prepare_for_quit()
        win.close()
        app.processEvents()
        assert cleaned == ["hook"]
        assert win.tray_icon is None

        # Calling cleanup again must remain idempotent.
        win.cleanup_desktop_integration()
        assert cleaned == ["hook"]
    finally:
        app.setQuitOnLastWindowClosed(prev_quit_on_last)
        if win.tray_icon is not None:
            win.prepare_for_quit()
            win.close()
            app.processEvents()
