"""Packaging-safe path resolution and FFmpeg/FFprobe binary discovery."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return True when running inside a frozen PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def bundle_root() -> Path:
    """Return the read-only bundle root (_MEIPASS when frozen, repo root in dev)."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parents[2]


def assets_dir() -> Path:
    """Return the read-only bundled assets directory."""
    return bundle_root() / "assets"


def user_data_dir(*, ensure_exists: bool = False) -> Path:
    """Return the writable per-user data directory (%LOCALAPPDATA%\\LayerCut on Windows)."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share")))
    path = base / "LayerCut"
    if ensure_exists:
        path.mkdir(parents=True, exist_ok=True)
    return path


def cache_dir(*, ensure_exists: bool = False) -> Path:
    """Return the writable cache directory under user data."""
    path = user_data_dir(ensure_exists=ensure_exists) / "cache"
    if ensure_exists:
        path.mkdir(parents=True, exist_ok=True)
    return path


def proxies_dir(*, ensure_exists: bool = False) -> Path:
    """Return the writable proxy media directory under user data."""
    path = user_data_dir(ensure_exists=ensure_exists) / "proxies"
    if ensure_exists:
        path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(*, ensure_exists: bool = False) -> Path:
    """Return the writable AI models directory (%LOCALAPPDATA%\\LayerCut\\models on Windows)."""
    path = user_data_dir(ensure_exists=ensure_exists) / "models"
    if ensure_exists:
        path.mkdir(parents=True, exist_ok=True)
    return path


def ai_masks_dir(*, ensure_exists: bool = False) -> Path:
    """Return the writable cached AI mattes directory (%LOCALAPPDATA%\\LayerCut\\cache\\ai_masks)."""
    path = cache_dir(ensure_exists=ensure_exists) / "ai_masks"
    if ensure_exists:
        path.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir(*, ensure_exists: bool = False) -> Path:
    """Return the writable application logs directory (%LOCALAPPDATA%\\LayerCut\\logs)."""
    path = user_data_dir(ensure_exists=ensure_exists) / "logs"
    if ensure_exists:
        path.mkdir(parents=True, exist_ok=True)
    return path


def fonts_dir(*, ensure_exists: bool = False) -> Path:
    """Return the writable custom fonts directory (%LOCALAPPDATA%\\LayerCut\\fonts on Windows)."""
    path = user_data_dir(ensure_exists=ensure_exists) / "fonts"
    if ensure_exists:
        path.mkdir(parents=True, exist_ok=True)
    return path


def subprocess_creationflags() -> int:
    """Return Windows CREATE_NO_WINDOW flag so background subprocesses never flash consoles."""
    if sys.platform == "win32":
        return subprocess.CREATE_NO_WINDOW
    return 0


def _find_binary(name: str, env_var: str) -> Path:
    """Locate an external executable across env, bundled bin, PATH, and Windows WinGet locations."""
    exe_name = f"{name}.exe" if sys.platform == "win32" else name

    env_override = os.environ.get(env_var)
    if env_override:
        candidate = Path(env_override)
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"{env_var} points to missing executable: {candidate}")

    direct_candidates: list[Path] = [
        bundle_root() / "bin" / exe_name,
        user_data_dir() / "bin" / exe_name,
    ]
    for candidate in direct_candidates:
        if candidate.is_file():
            return candidate

    which_match = shutil.which(name) or shutil.which(exe_name)
    if which_match:
        return Path(which_match)

    if sys.platform == "win32":
        local_app_data = Path(
            os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))
        )
        winget_link = local_app_data / "Microsoft" / "WinGet" / "Links" / exe_name
        if winget_link.is_file():
            return winget_link

        winget_packages = local_app_data / "Microsoft" / "WinGet" / "Packages"
        if winget_packages.is_dir():
            for match in sorted(winget_packages.glob(f"Gyan.FFmpeg*/**/bin/{exe_name}")):
                if match.is_file():
                    return match

        for fallback in (
            Path(r"C:\ffmpeg\bin") / exe_name,
            Path(r"C:\Program Files\ffmpeg\bin") / exe_name,
        ):
            if fallback.is_file():
                return fallback

    raise FileNotFoundError(
        f"Could not find '{exe_name}'. Install FFmpeg (e.g. `winget install Gyan.FFmpeg`) "
        f"or set {env_var}."
    )


def find_ffmpeg() -> Path:
    """Return the path to the ffmpeg executable."""
    return _find_binary("ffmpeg", "LAYERCUT_FFMPEG_PATH")


def find_ffprobe() -> Path:
    """Return the path to the ffprobe executable."""
    return _find_binary("ffprobe", "LAYERCUT_FFPROBE_PATH")
