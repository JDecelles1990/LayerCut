"""Windows startup (HKCU Run) helpers without PySide6 dependencies."""

from __future__ import annotations

import sys
from pathlib import Path

from layercut.paths import is_frozen

STARTUP_VALUE_NAME = "LayerCut"
DEFAULT_RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"


def startup_supported() -> bool:
    """Return True when OS-level per-user startup registration is supported."""
    return sys.platform == "win32"


def resolve_gui_executable(executable: str | Path | None = None) -> Path:
    """Resolve the GUI-capable executable (preferring pythonw.exe when not frozen)."""
    exe_path = Path(executable if executable is not None else sys.executable).resolve()
    if is_frozen() or sys.platform != "win32":
        return exe_path
    if exe_path.name.lower() == "python.exe":
        pythonw = exe_path.with_name("pythonw.exe")
        if pythonw.is_file():
            return pythonw
    return exe_path


def build_startup_command(
    *,
    executable: str | Path | None = None,
    frozen: bool | None = None,
    tray: bool = True,
) -> str:
    """Build the command line stored in HKCU\\...\\Run for launching LayerCut."""
    use_frozen = is_frozen() if frozen is None else bool(frozen)
    exe_path = (
        Path(executable if executable is not None else sys.executable).resolve()
        if use_frozen
        else resolve_gui_executable(executable)
    )
    parts = [f'"{exe_path}"']
    if not use_frozen:
        parts.extend(["-m", "layercut"])
    if tray:
        parts.append("--tray")
    return " ".join(parts)


def is_startup_enabled(*, run_key_path: str = DEFAULT_RUN_KEY_PATH) -> bool:
    """Return True if the LayerCut startup Run registry entry exists and is non-empty."""
    if not startup_supported():
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, run_key_path, 0, winreg.KEY_READ) as key:
            value, _reg_type = winreg.QueryValueEx(key, STARTUP_VALUE_NAME)
    except FileNotFoundError:
        return False
    except OSError:
        return False
    return isinstance(value, str) and bool(value.strip())


def get_startup_command(*, run_key_path: str = DEFAULT_RUN_KEY_PATH) -> str | None:
    """Return the currently registered startup command string, or None if absent."""
    if not startup_supported():
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, run_key_path, 0, winreg.KEY_READ) as key:
            value, _reg_type = winreg.QueryValueEx(key, STARTUP_VALUE_NAME)
    except FileNotFoundError:
        return None
    except OSError:
        return None
    if isinstance(value, str) and value.strip():
        return value
    return None


def set_startup_enabled(
    enabled: bool,
    *,
    command: str | None = None,
    run_key_path: str = DEFAULT_RUN_KEY_PATH,
) -> bool:
    """Enable or disable LayerCut auto-start under HKCU\\...\\Run.

    Returns the resulting enabled state on Windows, or False on unsupported platforms.
    """
    if not startup_supported():
        return False
    import winreg

    if enabled:
        cmd = command if command is not None else build_startup_command(tray=True)
        with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER,
            run_key_path,
            0,
            winreg.KEY_SET_VALUE,
        ) as key:
            winreg.SetValueEx(key, STARTUP_VALUE_NAME, 0, winreg.REG_SZ, cmd)
        return True

    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            run_key_path,
            0,
            winreg.KEY_SET_VALUE,
        ) as key:
            winreg.DeleteValue(key, STARTUP_VALUE_NAME)
    except FileNotFoundError:
        pass
    return False
