r"""Capture sandboxed 1280x720 OpenGL 3.3 Core screenshots for LayerCut's README showcase.

Usage:
    .\.venv\Scripts\python.exe scripts\capture_screenshots.py
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import time
import wave
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

# Ensure repository root src/ is importable if run outside editable install.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Guardrail: Never run in Qt offscreen mode (breaks OpenGL 3.3 Core & system fonts on Windows).
if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
    os.environ.pop("QT_QPA_PLATFORM", None)

# Critical Windows WinGet order: resolve FFmpeg/FFprobe BEFORE redirecting LOCALAPPDATA.
from layercut.paths import find_ffmpeg, find_ffprobe, user_data_dir  # noqa: E402

os.environ.setdefault("LAYERCUT_FFMPEG_PATH", str(find_ffmpeg()))
os.environ.setdefault("LAYERCUT_FFPROBE_PATH", str(find_ffprobe()))

# Redirect all writable LayerCut paths to a fresh TemporaryDirectory BEFORE importing/creating UI.
_SANDBOX = tempfile.TemporaryDirectory(prefix="layercut_screenshots_")
_SANDBOX_ROOT = Path(_SANDBOX.name)
os.environ["LOCALAPPDATA"] = str(_SANDBOX_ROOT / "localappdata")
os.environ["XDG_DATA_HOME"] = str(_SANDBOX_ROOT / "xdg_data")

_resolved_user_data = user_data_dir(ensure_exists=True).resolve()
if not _resolved_user_data.is_relative_to(_SANDBOX_ROOT.resolve()):
    raise RuntimeError(
        f"Sandbox redirect failed: user_data_dir()={_resolved_user_data} "
        f"is not inside {_SANDBOX_ROOT.resolve()}"
    )

from PySide6.QtCore import QEventLoop, QPoint, QTimer  # noqa: E402
from PySide6.QtGui import QCursor, QGuiApplication, QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QSplitter  # noqa: E402

from layercut.ai import write_grayscale_mp4  # noqa: E402
from layercut.core.editing import create_default_project, replace_beat_markers  # noqa: E402
from layercut.core.media_probe import MediaInfo, probe_media  # noqa: E402
from layercut.core.models import (  # noqa: E402
    BlendMode,
    CalloutStyle,
    CanvasCallout,
    Clip,
    ColorGrade,
    CutoutEffect,
    CutoutMode,
    Project,
    ResolutionPreset,
    TextAlign,
    TimelineMarker,
    Transform,
    TransformKeyframe,
    VideoFx,
)
from layercut.main import configure_default_surface_format  # noqa: E402
from layercut.preview.callout_renderer import is_font_available  # noqa: E402
from layercut.ui.aurora import install_aurora_fx  # noqa: E402
from layercut.ui.desktop_integration import build_app_icon  # noqa: E402
from layercut.ui.export_dialog import ExportDialog  # noqa: E402
from layercut.ui.main_window import MainWindow  # noqa: E402
from layercut.ui.theme import DARK_STYLESHEET  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "docs" / "screenshots"
VIDEO_W = 1280
VIDEO_H = 720
FPS = 30
DURATION_SEC = 4.0
NUM_FRAMES = int(round(DURATION_SEC * FPS))


def _encode_rgb_mp4(
    output_path: Path,
    frame_generator: np.ndarray | list[np.ndarray],
    *,
    fps: int = FPS,
) -> Path:
    """Encode HxWx3 uint8 RGB frames via PyAV with Fraction(1, 90000) timebase and monotonic PTS."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames = frame_generator
    h, w = frames[0].shape[:2]
    tb = Fraction(1, 90000)
    pts_step = int(round(90000 / fps))

    container = av.open(str(output_path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=Fraction(fps, 1))
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.time_base = tb
        stream.options = {"preset": "ultrafast", "crf": "18"}
        for idx, rgb in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(rgb, dtype=np.uint8), format="rgb24"
            ).reformat(format="yuv420p")
            vf.time_base = tb
            vf.pts = idx * pts_step
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    finally:
        container.close()
    return output_path


def _generate_aurora_horizon(media_dir: Path) -> Path:
    """Vibrant dark-indigo aurora sky, drifting bokeh rings, gold horizon arc, and perspective grid."""
    # Render at 640x360 then upscale 2x via crisp nearest/linear mix for fast generation and sharp bands.
    w, h = 640, 360
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / float(w - 1)
    yn = yy / float(h - 1)

    # Static base sky gradient (deep navy -> violet -> teal -> horizon dark slate)
    base_r = 10.0 + 58.0 * np.exp(-((yn - 0.56) / 0.24) ** 2) + 22.0 * (1.0 - yn)
    base_g = 12.0 + 36.0 * np.exp(-((yn - 0.42) / 0.28) ** 2) + 88.0 * np.exp(-((yn - 0.62) / 0.14) ** 2)
    base_b = 34.0 + 115.0 * np.exp(-((yn - 0.35) / 0.32) ** 2) + 52.0 * (1.0 - yn)

    # Warm gold/amber horizon sun arc
    sun_dx = (xn - 0.34) * 1.45
    sun_dy = (yn - 0.64) * 1.0
    sun_dist = np.sqrt(sun_dx * sun_dx + sun_dy * sun_dy)
    sun_core = np.clip(1.0 - sun_dist / 0.21, 0.0, 1.0) ** 1.6
    sun_halo = np.exp(-(sun_dist / 0.34) ** 2) * 0.75
    horizon_mask = (yn <= 0.68).astype(np.float32)

    # Lower-third perspective grid lines
    floor_mask = (yn > 0.64).astype(np.float32)
    depth = np.clip((yn - 0.64) / 0.36, 0.008, 1.0)
    persp_x = (xn - 0.5) / depth
    vlines = np.exp(-((np.abs((persp_x * 2.4 + 0.5) % 1.0 - 0.5)) / 0.045) ** 2)
    inv_depth = 1.0 / (depth + 0.08)

    # Subtle distant mountain silhouette along the horizon
    ridge = (
        0.64
        - 0.055 * np.abs(np.sin(xn * 5.2 + 0.4))
        - 0.032 * np.abs(np.sin(xn * 11.7 + 1.3))
        - 0.015 * np.sin(xn * 23.0)
    )
    mountain_mask = ((yn >= ridge) & (yn <= 0.66)).astype(np.float32)

    # Static starfield
    rng = np.random.default_rng(42)
    star_layer = np.zeros((h, w), dtype=np.float32)
    sx = rng.integers(4, w - 4, size=140)
    sy = rng.integers(4, int(h * 0.54), size=140)
    sb = rng.uniform(0.35, 1.0, size=140)
    for x0, y0, br in zip(sx, sy, sb):
        star_layer[y0 - 1 : y0 + 2, x0 - 1 : x0 + 2] += br * 0.35
        star_layer[y0, x0] = br

    out_path = media_dir / "aurora_horizon.mp4"
    tb = Fraction(1, 90000)
    pts_step = int(round(90000 / FPS))

    container = av.open(str(out_path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=Fraction(FPS, 1))
        stream.width = VIDEO_W
        stream.height = VIDEO_H
        stream.pix_fmt = "yuv420p"
        stream.time_base = tb
        stream.options = {"preset": "ultrafast", "crf": "17"}

        for idx in range(NUM_FRAMES):
            t = idx / float(FPS)
            phase = t * 1.15

            # Sweeping aurora ribbons
            wave1 = 0.24 + 0.08 * np.sin(xn * 6.5 + phase) + 0.04 * np.cos(xn * 12.0 - phase * 0.8)
            wave2 = 0.38 + 0.07 * np.cos(xn * 5.3 - phase * 0.9) + 0.03 * np.sin(xn * 9.5 + phase)
            ribbon1 = np.exp(-((yn - wave1) / 0.075) ** 2) * (0.55 + 0.45 * np.sin(xn * 4.2 + phase))
            ribbon2 = np.exp(-((yn - wave2) / 0.09) ** 2) * (0.50 + 0.50 * np.cos(xn * 3.8 - phase * 0.7))

            r = base_r + ribbon1 * 38.0 + ribbon2 * 165.0 + sun_halo * 215.0 * horizon_mask + sun_core * 255.0 * horizon_mask
            g = base_g + ribbon1 * 215.0 + ribbon2 * 52.0 + sun_halo * 110.0 * horizon_mask + sun_core * 205.0 * horizon_mask
            b = base_b + ribbon1 * 185.0 + ribbon2 * 225.0 + sun_halo * 45.0 * horizon_mask + sun_core * 110.0 * horizon_mask

            # Stars above mountains
            above_ridge = (yn < ridge - 0.005).astype(np.float32)
            r += star_layer * 210.0 * above_ridge
            g += star_layer * 225.0 * above_ridge
            b += star_layer * 255.0 * above_ridge

            # Darken silhouette ridge
            r = r * (1.0 - 0.82 * mountain_mask) + 12.0 * mountain_mask
            g = g * (1.0 - 0.82 * mountain_mask) + 10.0 * mountain_mask
            b = b * (1.0 - 0.76 * mountain_mask) + 28.0 * mountain_mask

            # Animated glowing horizon grid
            hlines = np.exp(-((np.abs((inv_depth * 0.38 - phase * 0.8) % 1.0 - 0.5)) / 0.065) ** 2)
            grid_glow = floor_mask * np.clip(vlines * 0.75 + hlines * 0.9, 0.0, 1.0) * (0.45 + 0.55 * depth)
            floor_base = floor_mask * (0.55 + 0.45 * (1.0 - depth))
            r = r * (1.0 - 0.65 * floor_mask) + floor_base * 14.0 + grid_glow * 48.0
            g = g * (1.0 - 0.65 * floor_mask) + floor_base * 18.0 + grid_glow * 225.0
            b = b * (1.0 - 0.65 * floor_mask) + floor_base * 44.0 + grid_glow * 255.0

            # Bright horizon seam line
            seam = np.exp(-((yn - 0.64) / 0.008) ** 2)
            r += seam * 180.0
            g += seam * 245.0
            b += seam * 255.0

            # Drifting bokeh circles
            for bi in range(6):
                bx = (0.12 + bi * 0.16 + 0.05 * math.sin(phase * 0.9 + bi * 1.4))
                by = 0.20 + 0.28 * (0.5 + 0.5 * math.cos(phase * 0.6 + bi * 2.1))
                rad = 0.032 + 0.012 * (bi % 3)
                d = np.sqrt(((xn - bx) * 1.77) ** 2 + (yn - by) ** 2)
                ring = np.exp(-((d - rad * 0.75) / 0.010) ** 2) * 0.35 + np.exp(-(d / rad) ** 2) * 0.16
                if bi % 2 == 0:
                    r += ring * 70.0
                    g += ring * 235.0
                    b += ring * 255.0
                else:
                    r += ring * 255.0
                    g += ring * 105.0
                    b += ring * 220.0

            rgb_small = np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)
            vf = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(rgb_small), format="rgb24"
            ).reformat(width=VIDEO_W, height=VIDEO_H, format="yuv420p")
            vf.time_base = tb
            vf.pts = idx * pts_step
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    finally:
        container.close()
    return out_path


def _generate_studio_creator_and_matte(media_dir: Path) -> tuple[Path, Path]:
    """Generate a stylized studio silhouette video + matching grayscale matte MP4."""
    w, h = 640, 360
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / float(w - 1)
    yn = yy / float(h - 1)

    # Contrasting warm dark-slate studio background with studio grid
    bg_r = 46.0 + 30.0 * (1.0 - yn)
    bg_g = 34.0 + 20.0 * (1.0 - yn)
    bg_b = 42.0 + 26.0 * (1.0 - yn)
    grid_x = (np.abs((xx % 32.0) - 16.0) < 0.8).astype(np.float32)
    grid_y = (np.abs((yy % 32.0) - 16.0) < 0.8).astype(np.float32)
    grid = np.clip(grid_x + grid_y, 0.0, 1.0) * 14.0
    bg_rgb = np.stack([bg_r + grid, bg_g + grid * 0.8, bg_b + grid], axis=-1)

    video_path = media_dir / "studio_creator.mp4"
    matte_path = media_dir / "studio_creator_matte.mp4"
    matte_frames: list[np.ndarray] = []

    tb = Fraction(1, 90000)
    pts_step = int(round(90000 / FPS))
    container = av.open(str(video_path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=Fraction(FPS, 1))
        stream.width = VIDEO_W
        stream.height = VIDEO_H
        stream.pix_fmt = "yuv420p"
        stream.time_base = tb
        stream.options = {"preset": "ultrafast", "crf": "17"}

        for idx in range(NUM_FRAMES):
            t = idx / float(FPS)
            cx = 0.50 + 0.03 * math.sin(t * 1.4)
            cy = 0.012 * math.cos(t * 1.9)

            # Stylized creator silhouette: head + neck + shoulders/torso + raised waving arm/hand
            head_d = np.sqrt(((xn - cx) / 0.088) ** 2 + ((yn - (0.31 + cy)) / 0.145) ** 2)
            neck = (np.abs(xn - cx) < 0.036) & (yn >= 0.42 + cy) & (yn <= 0.54 + cy)
            torso_d = np.sqrt(((xn - cx) / 0.19) ** 2 + ((yn - (0.86 + cy)) / 0.37) ** 2)

            # Raised stylized forearm + open palm/hand to showcase BODY_PLUS_HANDS
            arm_x0, arm_y0 = cx - 0.145, 0.64 + cy
            hand_cx = cx - 0.245 + 0.015 * math.sin(t * 2.2)
            hand_cy = 0.43 + cy
            vx, vy = hand_cx - arm_x0, hand_cy - arm_y0
            seg_len2 = vx * vx + vy * vy
            proj = np.clip(((xn - arm_x0) * vx + (yn - arm_y0) * vy) / max(1e-6, seg_len2), 0.0, 1.0)
            arm_d = np.sqrt(((xn - (arm_x0 + proj * vx)) * 1.77) ** 2 + (yn - (arm_y0 + proj * vy)) ** 2)
            palm_d = np.sqrt(((xn - hand_cx) / 0.038) ** 2 + ((yn - (hand_cy - 0.018)) / 0.056) ** 2)

            # Small stylized fingers radiating above palm
            fingers = np.zeros((h, w), dtype=bool)
            for fi, (fdx, fdy) in enumerate(((-0.028, -0.068), (-0.010, -0.082), (0.010, -0.082), (0.028, -0.066))):
                fx, fy = hand_cx + fdx, hand_cy - 0.01 + fdy
                fx0, fy0 = hand_cx + fdx * 0.45, hand_cy - 0.025
                fvx, fvy = fx - fx0, fy - fy0
                fproj = np.clip(((xn - fx0) * fvx + (yn - fy0) * fvy) / max(1e-6, fvx * fvx + fvy * fvy), 0.0, 1.0)
                fd = np.sqrt(((xn - (fx0 + fproj * fvx)) * 1.77) ** 2 + (yn - (fy0 + fproj * fvy)) ** 2)
                fingers |= fd < 0.015

            mask_bool = (head_d <= 1.0) | neck | (torso_d <= 1.0) | (arm_d <= 0.048) | (palm_d <= 1.0) | fingers
            # Compute smooth subject shading (violet/indigo body with cyan/magenta rim accents)
            rim_head = np.clip((head_d - 0.72) / 0.28, 0.0, 1.0)
            rim_torso = np.clip((torso_d - 0.75) / 0.25, 0.0, 1.0)
            rim = np.maximum(rim_head, rim_torso)
            sheen = np.exp(-((xn - (cx - 0.06)) / 0.14) ** 2) * np.exp(-((yn - 0.44) / 0.34) ** 2)

            subj_r = 28.0 + 78.0 * sheen + 150.0 * rim * np.clip(xn - cx + 0.5, 0.0, 1.0)
            subj_g = 22.0 + 58.0 * sheen + 210.0 * rim * np.clip(cx - xn + 0.5, 0.0, 1.0)
            subj_b = 76.0 + 135.0 * sheen + 180.0 * rim

            # Subtle visor / highlight band on head silhouette for crisp character read
            visor = np.exp(-((yn - (0.30 + cy)) / 0.022) ** 2) * np.exp(-((xn - cx) / 0.065) ** 2)
            subj_r += visor * 60.0
            subj_g += visor * 225.0
            subj_b += visor * 255.0

            subj_rgb = np.stack([subj_r, subj_g, subj_b], axis=-1)
            alpha = mask_bool.astype(np.float32)[..., None]
            frame_rgb = np.clip(bg_rgb * (1.0 - alpha) + subj_rgb * alpha, 0, 255).astype(np.uint8)

            vf = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(frame_rgb), format="rgb24"
            ).reformat(width=VIDEO_W, height=VIDEO_H, format="yuv420p")
            vf.time_base = tb
            vf.pts = idx * pts_step
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    finally:
        container.close()

    # Build matching 1280x720 grayscale matte frames using nearest 2x upsample for crisp edges.
    for idx in range(NUM_FRAMES):
        t = idx / float(FPS)
        cx = 0.50 + 0.03 * math.sin(t * 1.4)
        cy = 0.012 * math.cos(t * 1.9)

        head_d = np.sqrt(((xn - cx) / 0.088) ** 2 + ((yn - (0.31 + cy)) / 0.145) ** 2)
        neck = (np.abs(xn - cx) < 0.036) & (yn >= 0.42 + cy) & (yn <= 0.54 + cy)
        torso_d = np.sqrt(((xn - cx) / 0.19) ** 2 + ((yn - (0.86 + cy)) / 0.37) ** 2)

        arm_x0, arm_y0 = cx - 0.145, 0.64 + cy
        hand_cx = cx - 0.245 + 0.015 * math.sin(t * 2.2)
        hand_cy = 0.43 + cy
        vx, vy = hand_cx - arm_x0, hand_cy - arm_y0
        seg_len2 = vx * vx + vy * vy
        proj = np.clip(((xn - arm_x0) * vx + (yn - arm_y0) * vy) / max(1e-6, seg_len2), 0.0, 1.0)
        arm_d = np.sqrt(((xn - (arm_x0 + proj * vx)) * 1.77) ** 2 + (yn - (arm_y0 + proj * vy)) ** 2)
        palm_d = np.sqrt(((xn - hand_cx) / 0.038) ** 2 + ((yn - (hand_cy - 0.018)) / 0.056) ** 2)

        fingers = np.zeros((h, w), dtype=bool)
        for fdx, fdy in ((-0.028, -0.068), (-0.010, -0.082), (0.010, -0.082), (0.028, -0.066)):
            fx, fy = hand_cx + fdx, hand_cy - 0.01 + fdy
            fx0, fy0 = hand_cx + fdx * 0.45, hand_cy - 0.025
            fvx, fvy = fx - fx0, fy - fy0
            fproj = np.clip(((xn - fx0) * fvx + (yn - fy0) * fvy) / max(1e-6, fvx * fvx + fvy * fvy), 0.0, 1.0)
            fd = np.sqrt(((xn - (fx0 + fproj * fvx)) * 1.77) ** 2 + (yn - (fy0 + fproj * fvy)) ** 2)
            fingers |= fd < 0.015

        mask_small = ((head_d <= 1.0) | neck | (torso_d <= 1.0) | (arm_d <= 0.048) | (palm_d <= 1.0) | fingers).astype(np.uint8) * 255
        matte_frames.append(mask_small)

    write_grayscale_mp4(matte_path, matte_frames, fps=float(FPS))
    return video_path, matte_path


def _generate_prism_light_leak(media_dir: Path) -> Path:
    """Anamorphic diagonal light-leak ribbons + sleek translucent frame border on black for Screen blend."""
    w, h = 640, 360
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / float(w - 1)
    yn = yy / float(h - 1)

    dur = 3.4
    n_frames = int(round(dur * FPS))
    out_path = media_dir / "prism_light_leak.mp4"

    # Crisp corner-bracketed light frame card near center
    in_rect = (xn >= 0.14) & (xn <= 0.86) & (yn >= 0.14) & (yn <= 0.86)
    border_x = (np.abs(xn - 0.14) < 0.008) | (np.abs(xn - 0.86) < 0.008)
    border_y = (np.abs(yn - 0.14) < 0.014) | (np.abs(yn - 0.86) < 0.014)
    thin_border = (
        ((border_x & (yn >= 0.14) & (yn <= 0.86)) | (border_y & (xn >= 0.14) & (xn <= 0.86)))
    ).astype(np.float32)

    tb = Fraction(1, 90000)
    pts_step = int(round(90000 / FPS))
    container = av.open(str(out_path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=Fraction(FPS, 1))
        stream.width = VIDEO_W
        stream.height = VIDEO_H
        stream.pix_fmt = "yuv420p"
        stream.time_base = tb
        stream.options = {"preset": "ultrafast", "crf": "17"}

        for idx in range(n_frames):
            t = idx / float(FPS)
            shift = 0.16 * math.sin(t * 1.45)

            diag1 = (xn * 0.72 + yn * 0.68) - (0.58 + shift)
            diag2 = (xn * 0.72 + yn * 0.68) - (0.76 - shift * 0.8)
            flare_y = np.exp(-((yn - (0.28 + 0.04 * math.cos(t * 1.1))) / 0.05) ** 2)
            flare_x = np.exp(-((xn - (0.36 + 0.12 * math.sin(t * 0.9))) / 0.34) ** 2)

            amber = np.exp(-(diag1 / 0.095) ** 2) * 0.92
            magenta = np.exp(-(diag2 / 0.115) ** 2) * 0.78
            cyan_streak = flare_y * flare_x * 0.95

            r = amber * 255.0 + magenta * 245.0 + cyan_streak * 45.0 + thin_border * 110.0
            g = amber * 145.0 + magenta * 58.0 + cyan_streak * 225.0 + thin_border * 215.0
            b = amber * 42.0 + magenta * 235.0 + cyan_streak * 255.0 + thin_border * 255.0

            # Gentle soft interior glow
            inner_glow = in_rect.astype(np.float32) * 0.06
            r += inner_glow * 120.0
            g += inner_glow * 160.0
            b += inner_glow * 255.0

            rgb_small = np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)
            vf = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(rgb_small), format="rgb24"
            ).reformat(width=VIDEO_W, height=VIDEO_H, format="yuv420p")
            vf.time_base = tb
            vf.pts = idx * pts_step
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
    finally:
        container.close()
    return out_path


def _generate_synth_beat_wav(media_dir: Path) -> Path:
    """Synthesize a crisp 4.0s 120 BPM electronic beat WAV with strong peaks every 0.5s."""
    sr = 48000
    n_samples = int(round(DURATION_SEC * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    signal = np.zeros(n_samples, dtype=np.float32)
    beat_times = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
    for bt in beat_times:
        dt = t - bt
        active = dt >= 0.0
        dt_c = np.where(active, dt, 0.0)
        # Punchy pitch-dropped kick envelope
        env = np.where(active, np.exp(-dt_c * 14.0), 0.0)
        freq_sweep = 48.0 + 135.0 * np.exp(-dt_c * 24.0)
        kick = np.sin(2.0 * np.pi * freq_sweep * dt_c) * env * 0.85
        signal += kick

    # Offbeat hi-hat shimmer + subtle bass pad swell
    for ht in (0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75):
        dt = t - ht
        active = dt >= 0.0
        dt_c = np.where(active, dt, 0.0)
        env = np.where(active, np.exp(-dt_c * 42.0), 0.0)
        signal += np.sin(2.0 * np.pi * 6200.0 * dt_c) * env * 0.14

    bass = 0.22 * np.sin(2.0 * np.pi * 110.0 * t) * (0.55 + 0.45 * np.sin(2.0 * np.pi * 1.0 * t))
    signal = np.clip(signal + bass, -0.98, 0.98)

    left = signal
    right = np.clip(signal * 0.96 + 0.08 * np.sin(2.0 * np.pi * 220.0 * t), -0.98, 0.98)
    interleaved = np.empty(n_samples * 2, dtype=np.int16)
    interleaved[0::2] = (left * 32767.0).astype(np.int16)
    interleaved[1::2] = (right * 32767.0).astype(np.int16)

    wav_path = media_dir / "synth_beat_120bpm.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())
    return wav_path


def _pick_display_font() -> str:
    for fam in ("Impact", "Arial Black", "Bahnschrift", "Segoe UI"):
        if is_font_available(fam):
            return fam
    return "Segoe UI"


def _build_showcase_project(
    media_dir: Path,
) -> tuple[Project, list[MediaInfo], dict[str, str]]:
    """Build synthetic multi-track showcase assets and a populated LayerCut Project."""
    aurora_path = _generate_aurora_horizon(media_dir)
    creator_path, matte_path = _generate_studio_creator_and_matte(media_dir)
    leak_path = _generate_prism_light_leak(media_dir)
    beat_path = _generate_synth_beat_wav(media_dir)

    media_infos = [
        probe_media(aurora_path),
        probe_media(creator_path),
        probe_media(leak_path),
        probe_media(beat_path),
    ]

    project = create_default_project(
        name="LayerCut Studio Showcase",
        resolution=ResolutionPreset.HD_720P,
        fps=FPS,
    )

    # V1: Aurora horizon backdrop with active 10-param Color Grading & subtle Video FX
    v1_clip = Clip(
        source_path=str(aurora_path),
        timeline_start=0.0,
        duration=DURATION_SEC,
        source_in=0.0,
        opacity=1.0,
        blend_mode=BlendMode.NORMAL,
        has_audio=False,
        color_grade=ColorGrade(
            exposure=0.14,
            contrast=1.24,
            saturation=1.35,
            vignette=0.32,
            brightness=0.04,
            temperature=0.22,
            tint=-0.08,
            highlights=0.18,
            shadows=-0.12,
            sharpness=0.40,
        ),
        video_fx=VideoFx(
            rgb_split=0.28,
            glitch=0.0,
            zoom_blur=0.16,
        ),
    )
    project.tracks[0].clips.append(v1_clip)

    # V2: Stylized creator silhouette with pre-seeded AI matte + Neon Body Outline/Glow
    v2_clip = Clip(
        source_path=str(creator_path),
        timeline_start=0.0,
        duration=DURATION_SEC,
        source_in=0.0,
        opacity=1.0,
        blend_mode=BlendMode.NORMAL,
        transform=Transform(scale=0.92, offset_x=170.0, offset_y=25.0, rotation_deg=0.0),
        has_audio=False,
        cutout=CutoutEffect(
            enabled=True,
            mode=CutoutMode.BODY_PLUS_HANDS,
            remove_background=True,
            matte_path=str(matte_path),
            outline_enabled=True,
            outline_color="#00f5ff",
            outline_thickness=8,
            outline_glow=18,
            outline_opacity=1.0,
            matte_threshold=0.5,
        ),
    )
    project.tracks[1].clips.append(v2_clip)

    # V3: Prism light-leak overlay (Screen blend) with 3 TransformKeyframe animation pins
    v3_clip = Clip(
        source_path=str(leak_path),
        timeline_start=0.3,
        duration=3.4,
        source_in=0.0,
        opacity=0.60,
        blend_mode=BlendMode.SCREEN,
        transform=Transform(scale=0.62, offset_x=-215.0, offset_y=-10.0, rotation_deg=-4.0),
        has_audio=False,
        keyframes=[
            TransformKeyframe(
                time_offset=0.0,
                offset_x=-255.0,
                offset_y=-25.0,
                scale=0.58,
                opacity=0.56,
                rotation_deg=-7.5,
            ),
            TransformKeyframe(
                time_offset=1.4,
                offset_x=-195.0,
                offset_y=-8.0,
                scale=0.64,
                opacity=0.62,
                rotation_deg=-2.5,
            ),
            TransformKeyframe(
                time_offset=3.1,
                offset_x=-110.0,
                offset_y=12.0,
                scale=0.60,
                opacity=0.52,
                rotation_deg=4.5,
            ),
        ],
    )
    project.tracks[2].clips.append(v3_clip)

    # A1: Synthesized 120 BPM beat loop
    a1_clip = Clip(
        source_path=str(beat_path),
        timeline_start=0.0,
        duration=DURATION_SEC,
        source_in=0.0,
        has_audio=True,
        volume=0.85,
    )
    project.tracks[4].clips.append(a1_clip)

    # Beat & manual ruler markers
    replace_beat_markers(project, [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    project.markers.append(
        TimelineMarker(time_sec=0.25, label="Intro", color="#f59e0b", kind="manual")
    )
    project.markers.append(
        TimelineMarker(time_sec=2.0, label="Drop", color="#22d3ee", kind="manual")
    )
    project.markers.sort(key=lambda m: (m.time_sec, m.id))

    # Multi-font CanvasCallout text overlays (non-overlapping on the Text & Callouts lane)
    title_font = _pick_display_font()
    title_callout = CanvasCallout(
        text="LAYERCUT\nSTUDIO FX",
        timeline_start=0.15,
        duration=2.45,
        offset_x=-265.0,
        offset_y=-22.0,
        scale=1.0,
        opacity=1.0,
        style=CalloutStyle.TEXT_OUTLINE,
        font_family=title_font,
        font_size=64,
        bold=True,
        align=TextAlign.LEFT,
        text_color="#ffffff",
        color="#22d3ee",
        stroke_color="#000000",
        stroke_width=7,
        shadow_enabled=True,
        rotation_deg=-4.5,
        keyframes=[
            TransformKeyframe(
                time_offset=0.0,
                offset_x=-305.0,
                offset_y=-30.0,
                scale=0.92,
                opacity=0.95,
                rotation_deg=-8.0,
                text_color="#ffffff",
            ),
            TransformKeyframe(
                time_offset=1.45,
                offset_x=-260.0,
                offset_y=-18.0,
                scale=1.02,
                opacity=1.0,
                rotation_deg=-4.5,
                text_color="#22d3ee",
            ),
            TransformKeyframe(
                time_offset=2.35,
                offset_x=-230.0,
                offset_y=4.0,
                scale=1.06,
                opacity=1.0,
                rotation_deg=2.0,
                text_color="#facc15",
            ),
        ],
    )

    badge_callout = CanvasCallout(
        text="GLSL 3.3 LIVE",
        timeline_start=2.70,
        duration=1.20,
        offset_x=290.0,
        offset_y=-215.0,
        scale=0.95,
        opacity=1.0,
        style=CalloutStyle.PIN_BADGE,
        font_family="Segoe UI",
        font_size=26,
        bold=True,
        color="#f59e0b",
        text_color="#ffffff",
        shadow_enabled=True,
        keyframes=[
            TransformKeyframe(
                time_offset=0.0,
                offset_x=290.0,
                offset_y=-228.0,
                scale=0.90,
                opacity=0.95,
                rotation_deg=0.0,
            ),
            TransformKeyframe(
                time_offset=1.10,
                offset_x=290.0,
                offset_y=-206.0,
                scale=1.0,
                opacity=1.0,
                rotation_deg=2.0,
            ),
        ],
    )
    project.callouts.extend([title_callout, badge_callout])

    ids = {
        "v1": v1_clip.id,
        "v2": v2_clip.id,
        "v3": v3_clip.id,
        "a1": a1_clip.id,
        "title_callout": title_callout.id,
        "badge_callout": badge_callout.id,
        "beat_path": str(beat_path),
    }
    return project, media_infos, ids


def _wait_ms(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()
    QApplication.processEvents()


def _wait_for_frame(
    win: MainWindow,
    delivered_gens: list[int],
    min_gen: int,
    *,
    timeout_sec: float = 5.0,
) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if any(g >= min_gen for g in delivered_gens):
            break
        time.sleep(0.015)
    win.preview_panel._gl_canvas.update()
    win.repaint()
    _wait_ms(750)


def _qimage_to_rgb(img: QImage) -> np.ndarray:
    conv = img.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h, bpl = conv.width(), conv.height(), conv.bytesPerLine()
    raw = np.frombuffer(conv.constBits(), dtype=np.uint8, count=h * bpl)
    return raw.reshape(h, bpl)[:, : w * 4].reshape(h, w, 4)[..., :3].copy()


def _capture_window_png(
    win: MainWindow,
    screen,
    out_path: Path,
    *,
    verify_gl_viewport: bool = True,
) -> tuple[int, float, float | None, float | None]:
    """Capture MainWindow via desktop compositor rect grab and verify size & pixel variance."""
    win.raise_()
    win.activateWindow()
    QApplication.processEvents()

    geo = win.geometry()
    sgeo = screen.geometry()
    pixmap = screen.grabWindow(
        0,
        geo.x() - sgeo.x(),
        geo.y() - sgeo.y(),
        geo.width(),
        geo.height(),
    )
    if pixmap.isNull():
        raise RuntimeError(f"grabWindow returned a null pixmap for {out_path.name}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not pixmap.save(str(out_path), "PNG"):
        raise RuntimeError(f"Failed to save screenshot PNG: {out_path}")

    size_bytes = out_path.stat().st_size
    if size_bytes <= 15 * 1024:
        raise RuntimeError(
            f"{out_path.name} is too small ({size_bytes} bytes <= 15 KB)"
        )

    rgb = _qimage_to_rgb(pixmap.toImage())
    overall_var = float(np.var(rgb.astype(np.float32)))
    if overall_var <= 10.0:
        raise RuntimeError(
            f"{out_path.name} overall pixel variance too low: {overall_var:.2f}"
        )

    gl_var: float | None = None
    gl_mean: float | None = None
    if verify_gl_viewport:
        gl_widget = win.preview_panel._gl_canvas
        top_left = gl_widget.mapTo(win, QPoint(0, 0))
        scale_x = rgb.shape[1] / float(max(1, win.width()))
        scale_y = rgb.shape[0] / float(max(1, win.height()))
        x0 = max(0, int(round(top_left.x() * scale_x)) + 8)
        y0 = max(0, int(round(top_left.y() * scale_y)) + 8)
        x1 = min(rgb.shape[1], int(round((top_left.x() + gl_widget.width()) * scale_x)) - 8)
        y1 = min(rgb.shape[0], int(round((top_left.y() + gl_widget.height()) * scale_y)) - 8)
        if x1 <= x0 + 20 or y1 <= y0 + 20:
            raise RuntimeError(
                f"Invalid GL viewport sub-rect for {out_path.name}: {(x0, y0, x1, y1)}"
            )
        sub_rgb = rgb[y0:y1, x0:x1].astype(np.float32)
        gl_var = float(np.var(sub_rgb))
        gl_mean = float(np.mean(sub_rgb))
        if gl_var <= 25.0 or gl_mean <= 5.0:
            raise RuntimeError(
                f"{out_path.name}: GLPreviewWidget sub-rect looks blank/solid! "
                f"rect={(x0, y0, x1, y1)} mean={gl_mean:.2f} var={gl_var:.2f}"
            )

    return size_bytes, overall_var, gl_var, gl_mean


def _scroll_inspector_to_widget(win: MainWindow, widget, *, y_offset: int = 0) -> None:
    vbar = win.inspector._scroll_area.verticalScrollBar()
    content = win.inspector._scroll_area.widget()
    if content is None:
        return
    pos = widget.mapTo(content, QPoint(0, 0))
    vbar.setValue(max(0, pos.y() + y_offset))
    QApplication.processEvents()


def main() -> int:
    configure_default_surface_format()
    app = QApplication.instance()
    if app is None:
        app = QApplication([sys.argv[0]])
    assert isinstance(app, QApplication)
    app.setApplicationName("LayerCut")
    app.setWindowIcon(build_app_icon())
    app.setStyleSheet(DARK_STYLESHEET)

    # Failsafe quit timer so headless/GUI stalls never hang the terminal.
    QTimer.singleShot(35000, app.quit)

    screen = QGuiApplication.primaryScreen()
    if screen is None:
        raise RuntimeError("No primary screen available for desktop OpenGL screenshot capture.")

    print(f"Sandbox user_data_dir: {_resolved_user_data}")
    print("Synthesizing demo media inside sandbox...")
    media_dir = _SANDBOX_ROOT / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    project, media_infos, ids = _build_showcase_project(media_dir)

    win = MainWindow(minimize_to_tray=False)
    # Iridescent aurora glass chrome, frozen to a deterministic phase (no spotlight/intro).
    install_aurora_fx(win, animate=False, intro=False).freeze(11.0)
    delivered_gens: list[int] = []
    win.preview_panel._worker.frameReady.connect(lambda g, *_args: delivered_gens.append(int(g)))
    open_dialog: ExportDialog | None = None

    try:
        min_h = win.minimumSizeHint().height()
        if min_h > 700:
            raise RuntimeError(
                f"MainWindow.minimumSizeHint().height()={min_h} exceeds 700px budget!"
            )

        if win.preview_panel.is_using_cpu_fallback:
            raise RuntimeError(
                "OpenGL 3.3 Core unavailable; PreviewPanel fell back to CPU canvas."
            )

        # Mute audio output during screenshot capture.
        win.preview_panel.pause()
        audio_sink = win.preview_panel._audio_player._sink
        if audio_sink is not None:
            audio_sink.setVolume(0.0)

        avail = screen.availableGeometry()
        win_w = min(1280, avail.width())
        win_h = min(720, avail.height())
        win.resize(win_w, win_h)
        win.move(
            avail.x() + (avail.width() - win_w) // 2,
            avail.y() + (avail.height() - win_h) // 2,
        )

        # Tune splitter proportions cleanly for 1280x720 showcase readability.
        central = win.centralWidget()
        if isinstance(central, QSplitter):
            central.setSizes([315, 325])
            top_splitter = central.widget(0)
            if isinstance(top_splitter, QSplitter):
                top_splitter.setSizes([240, 580, 445])

        # Move OS cursor off the capture area so no busy/pointer cursor appears inside PNGs.
        QCursor.setPos(avail.x() + 2, avail.y() + 2)

        win.show()
        win.raise_()
        win.activateWindow()
        QApplication.processEvents()

        win.load_demo_result(project, media_infos, temp_dir=None)
        win.statusBar().showMessage(
            "LayerCut Studio Showcase  •  OpenGL 3.3 Core  •  4 Tracks  •  2 Callouts  •  9 Markers"
        )
        # Zoom timeline so the 4.0s clip fills ~80% of the visible lane width.
        win.timeline._zoom_slider.setValue(205)
        win.timeline._hscroll.setValue(0)
        QApplication.processEvents()

        # Wait for A1 audio waveform extraction so waveform peaks render crisply.
        wf_deadline = time.monotonic() + 5.0
        while time.monotonic() < wf_deadline:
            QApplication.processEvents()
            if win.timeline._waveform_cache.get_if_cached(ids["beat_path"]) is not None:
                break
            time.sleep(0.02)
        win.timeline._canvas.update()

        def _park(playhead: float) -> int:
            win.timeline.set_playhead(playhead, emit_signal=True)
            QApplication.processEvents()
            return win.preview_panel._generation_id

        # 1) hero.png — Main Multi-Layer Editor (1280x720)
        # Scroll timeline down so V3, V2, V1, and A1 (with waveform) are all visible under the ruler!
        win.timeline._vscroll.setValue(82)
        win.timeline.select_clip(ids["v3"])
        gen = _park(1.70)
        win.inspector._scroll_area.verticalScrollBar().setValue(0)
        _wait_for_frame(win, delivered_gens, gen)
        pins_bottom = (
            win.inspector._pins_card.mapTo(win.inspector._scroll_area.viewport(), QPoint(0, win.inspector._pins_card.height())).y()
        )
        vp_h = win.inspector._scroll_area.viewport().height()
        print(f"Animation Pins card bottom={pins_bottom}px vs Inspector viewport={vp_h}px")
        if pins_bottom > vp_h + 2:
            raise RuntimeError(
                f"Animation Pins card is clipped below Inspector viewport ({pins_bottom} > {vp_h})"
            )
        stats = _capture_window_png(win, screen, OUTPUT_DIR / "hero.png", verify_gl_viewport=True)
        print(
            f"[OK] hero.png  {stats[0]:>7} bytes | var={stats[1]:.1f} | "
            f"gl_var={stats[2]:.1f} gl_mean={stats[3]:.1f}"
        )

        # 2) keyframes_callouts.png — Multi-Font Text, Callouts & Rotation/Color Pins
        # Scroll timeline to top so the Text & Callouts lane with non-overlapping pills is front & center.
        win.timeline._vscroll.setValue(0)
        win.timeline.select_callout(ids["title_callout"])
        gen = _park(1.60)
        win.inspector._scroll_area.verticalScrollBar().setValue(0)
        _wait_for_frame(win, delivered_gens, gen)
        stats = _capture_window_png(
            win, screen, OUTPUT_DIR / "keyframes_callouts.png", verify_gl_viewport=True
        )
        print(
            f"[OK] keyframes_callouts.png  {stats[0]:>7} bytes | var={stats[1]:.1f} | "
            f"gl_var={stats[2]:.1f} gl_mean={stats[3]:.1f}"
        )

        # 3) color_and_fx.png — 10-Param Pro Color Grading & Video FX
        win.timeline._vscroll.setValue(82)
        win.timeline.select_clip(ids["v1"])
        gen = _park(2.10)
        # Align bottom of CapCut FX card inside Inspector viewport so both Color Grading & FX are visible.
        content = win.inspector._scroll_area.widget()
        if content is not None:
            fx_bottom = win.inspector._fx_card.mapTo(content, QPoint(0, win.inspector._fx_card.height())).y()
            vp_h = win.inspector._scroll_area.viewport().height()
            win.inspector._scroll_area.verticalScrollBar().setValue(max(0, fx_bottom - vp_h + 8))
        _wait_for_frame(win, delivered_gens, gen)
        stats = _capture_window_png(
            win, screen, OUTPUT_DIR / "color_and_fx.png", verify_gl_viewport=True
        )
        print(
            f"[OK] color_and_fx.png  {stats[0]:>7} bytes | var={stats[1]:.1f} | "
            f"gl_var={stats[2]:.1f} gl_mean={stats[3]:.1f}"
        )

        # 4) chroma_and_cutout.png — Local AI Cutout & Neon Body Outline
        win.timeline._vscroll.setValue(82)
        win.timeline.select_clip(ids["v2"])
        gen = _park(1.25)
        _scroll_inspector_to_widget(win, win.inspector._ai_card, y_offset=-12)
        _wait_for_frame(win, delivered_gens, gen)
        stats = _capture_window_png(
            win, screen, OUTPUT_DIR / "chroma_and_cutout.png", verify_gl_viewport=True
        )
        print(
            f"[OK] chroma_and_cutout.png  {stats[0]:>7} bytes | var={stats[1]:.1f} | "
            f"gl_var={stats[2]:.1f} gl_mean={stats[3]:.1f}"
        )

        # 5) export_dialog.png — FFmpeg Parity Export Dialog (sanitized output path, no export run)
        win.timeline._vscroll.setValue(82)
        win.timeline.select_clip(ids["v3"])
        gen = _park(1.70)
        win.inspector._scroll_area.verticalScrollBar().setValue(0)
        _wait_for_frame(win, delivered_gens, gen)

        open_dialog = ExportDialog(win.project, win)
        open_dialog._path_edit.setText(r"C:\Videos\LayerCut_Studio_Showcase.mp4")
        open_dialog._path_edit.deselect()
        open_dialog._path_edit.clearFocus()
        open_dialog.show()
        open_dialog._export_btn.setFocus()
        open_dialog.move(win.frameGeometry().center() - open_dialog.rect().center())
        open_dialog.raise_()
        open_dialog.activateWindow()

        probe_deadline = time.monotonic() + 5.0
        while time.monotonic() < probe_deadline:
            QApplication.processEvents()
            if "Probing" not in open_dialog._encoder_badge.text():
                break
            time.sleep(0.03)
        _wait_ms(450)
        stats = _capture_window_png(
            win, screen, OUTPUT_DIR / "export_dialog.png", verify_gl_viewport=False
        )
        print(f"[OK] export_dialog.png  {stats[0]:>7} bytes | var={stats[1]:.1f}")
        open_dialog.close()
        open_dialog = None
        QApplication.processEvents()

        print(f"All 5 screenshots captured successfully in {OUTPUT_DIR}")
        return 0
    finally:
        if open_dialog is not None:
            open_dialog.close()
        win.prepare_for_quit()
        win.close()
        app.processEvents()
        _SANDBOX.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
