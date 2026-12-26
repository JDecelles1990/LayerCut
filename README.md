<div align="center">

# LayerCut

**Windows 11 Multi-Layer Video Editor — Real-Time OpenGL 3.3 Core Preview & FFmpeg Parity Export**

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PySide6](https://img.shields.io/badge/UI-PySide6%20(Qt6)-41CD52?logo=qt&logoColor=white)
![OpenGL 3.3 Core](https://img.shields.io/badge/Preview-GLSL%203.3%20Core-5586A4?logo=opengl&logoColor=white)
![FFmpeg](https://img.shields.io/badge/Export-FFmpeg%20NVENC%20%2F%20x264-007808?logo=ffmpeg&logoColor=white)
![Platform Windows 11](https://img.shields.io/badge/Platform-Windows%2011-0078D4?logo=windows&logoColor=white)

<br/>

<img src="docs/screenshots/hero.png" alt="LayerCut main multi-layer video editor workspace at 1280x720" width="100%"/>

</div>

---

LayerCut is a fast, local-first desktop video editor built with **Python**, **PySide6**, **PyAV**, **OpenGL 3.3 Core (GLSL)**, and **FFmpeg**. It delivers real-time multi-layer compositing with automatic upright editing proxies, keyframed transforms and typography, 10-parameter color grading, creative FX, local AI auto-cutout with neon body outlines, motion tracking, beat detection, and hardware-accelerated export parity.

---

## Screenshots

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/screenshots/keyframes_callouts.png" alt="Multi-font text, callouts, and keyframed rotation and color pins" width="100%"/>
      <br/>
      <strong>Multi-Font Text, Callouts &amp; Rotation/Color Pins</strong>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/screenshots/color_and_fx.png" alt="10-parameter color grading and video FX controls with live GLSL preview" width="100%"/>
      <br/>
      <strong>10-Parameter Pro Color Grading &amp; Video FX</strong>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/screenshots/chroma_and_cutout.png" alt="Local AI auto-cutout and neon body outline with live glow" width="100%"/>
      <br/>
      <strong>Local AI Auto-Cutout &amp; Neon Body Outline</strong>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/screenshots/export_dialog.png" alt="Non-blocking FFmpeg export dialog with NVENC and x264 parity" width="100%"/>
      <br/>
      <strong>Hardware-Accelerated FFmpeg Parity Export</strong>
    </td>
  </tr>
</table>

---

## Key Features

- **Multi-Track Timeline (`V1`–`V4` + `A1`–`A2` + Text & Callouts):** Drag, trim, split, duplicate, copy/paste clips and tracks, snap to ruler/beat markers, and zoom smoothly with full `QUndoStack` undo/redo.
- **Real-Time OpenGL 3.3 Core Compositor:** Ping-pong FBO GLSL 330 shader pipeline with 8 shared blend modes (`normal`, `multiply`, `screen`, `overlay`, `add`, `darken`, `lighten`, `difference`), aspect-matched `540p` upright fast-editing proxies, lookahead frame prefetch, and CPU fallback when GL 3.3 is unavailable.
- **Animation Pins & Direct Canvas Controls:** Interactive `PreviewOverlay` selection, dragging, corner scaling, and rotation handles with piecewise-linear `TransformKeyframe` pins for position, scale, rotation (`-3600°` to `+3600°`), opacity, and callout text color.
- **Multi-Font Text & Callout Pins:** 7 built-in styles (`Text – Outline`, `Clean`, `Subtitle Box`, `Neon Glow`, `Pin Badge`, `Story Pill`, `Pointer Tag`), curated system fonts, custom `.ttf`/`.otf` font import, one-click presets, stroke, shadow, alignment, box opacity, letter spacing, and clip attachment.
- **10-Parameter Pro Color Grading & Video FX:** Live GLSL + FFmpeg parity controls for `Exposure`, `Contrast`, `Saturation`, `Brightness`, `Temperature`, `Tint`, `Highlights`, `Shadows`, `Sharpness`, and `Vignette`, plus `RGB Split`, `Glitch`, and `Zoom Blur`.
- **Local AI Auto-Cutout & Neon Outline:** Optional offline ONNX Runtime DirectML segmentation (Robust Video Matting + hand models) supporting `Body`, `Body + Hands`, and `Hands Only` modes with customizable neon outline color, thickness, glow, opacity, and edge tightness.
- **Smart Motion & Hand Tracking:** Off-thread OpenCV CSRT object tracking and 21-keypoint hand landmark tracking (palm, index tip, pinch point, wrist) with path smoothing and keyframe simplification.
- **Speed, Smooth Slow-Mo & Reverse:** Variable clip speed (`0.25x`–`8.0x`), reverse playback with pitch preservation toggle, frame blending / optical flow slow-mo modes, and automatic retimed preview caching.
- **Audio Waveforms & Beat-Sync Markers:** Off-thread 48kHz stereo PyAV mixing into `QAudioSink`, background downsampled waveform rendering, and pure-NumPy rhythmic beat detection dropping snap-ready markers on the timeline ruler.
- **FFmpeg Parity Export:** Background export across `16:9` and `9:16` `720p`/`1080p` presets at `30`/`60 fps` with automatic `h264_nvenc` detection, `libx264` fallback, live progress bar, elapsed timer, and safe cancellation.
- **Windows Desktop Integration:** System tray minimize/restore, single-instance handoff, global bring-to-front hotkey, and optional Windows startup entry.

---

## Export & Canvas Presets

| Orientation | Resolution | Framerates | Video / Audio |
| :--- | :--- | :--- | :--- |
| 16:9 Landscape | `1280x720` (720p HD) | 30 fps / 60 fps | H.264 (NVENC or libx264) + AAC 48 kHz |
| 16:9 Landscape | `1920x1080` (1080p Full HD) | 30 fps / 60 fps | H.264 (NVENC or libx264) + AAC 48 kHz |
| 9:16 Vertical | `720x1280` (720p HD) | 30 fps / 60 fps | H.264 (NVENC or libx264) + AAC 48 kHz |
| 9:16 Vertical | `1080x1920` (1080p Full HD) | 30 fps / 60 fps | H.264 (NVENC or libx264) + AAC 48 kHz |

Preview dynamically scales to `540p`-class proxy dimensions (`960x540` for `16:9`, `540x960` for `9:16`) with automatic `displaymatrix` rotation parity; exports always render from original source files at full preset resolution.

---

## Architecture

LayerCut follows strict model/view separation and Windows packaging hygiene:

```text
src/layercut/
├── core/       # Pure-Python dataclasses (Project, Track, Clip, Callout, Keyframes), editing ops, ffprobe
├── render/     # Pure-Python FFmpeg filter_complex builder & background exporter (zero PySide6 imports)
├── preview/    # PyAV proxy decoder/generator, GLSL 3.3 Core compositor, QPainter callouts, audio & waveforms
├── ai/         # Optional ONNX Runtime DirectML matte engine, hand detector & OpenCV CSRT object tracker
├── ui/         # PySide6 dark-mode workspace (MainWindow, MediaBin, PreviewPanel, Inspector, TimelineWidget)
├── paths.py    # Central packaging-safe paths (sys._MEIPASS vs %LOCALAPPDATA%\LayerCut)
└── startup.py  # Windows startup integration helper
```

- **Strict Separation:** `core/` and `render/` never import `PySide6`; timeline time/pixel math routes exclusively through `TimelineScale`.
- **Single Source of Truth:** Shared `BlendMode` enum and grading/FX/callout parameters drive the `.lcut.json` schema, GLSL preview shaders, and FFmpeg `filter_complex` graph.
- **Windows Subprocess Hygiene:** Every `ffmpeg` / `ffprobe` call passes `creationflags=subprocess.CREATE_NO_WINDOW` and runs off the Qt UI thread with cancellation flags.
- **`1280x720` Height Budget:** `MainWindow.minimumSizeHint().height() <= 700` is enforced in tests so controls and Animation Pins remain accessible on Windows 11 DPI-scaled displays.
- **Human-Readable Projects:** Projects save as versioned `.lcut.json` files referencing original media without duplicating heavy binaries.

---

## Getting Started

### Prerequisites
- **Windows 11** (or desktop OS with OpenGL 3.3+ support)
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (or standard `venv`/`pip`)
- **FFmpeg & FFprobe** on `PATH` (e.g., `winget install Gyan.FFmpeg`) or configured via `LAYERCUT_FFMPEG_PATH` / `LAYERCUT_FFPROBE_PATH`

### Install & Run

```powershell
# Core editor dependencies
uv sync

# Optional: include local AI cutout & motion/hand tracking extras
uv sync --extra ai --extra track

# Launch the editor
uv run layercut

# Launch with a synthesized 2-layer Screen Blend demo project
uv run layercut --demo

# Open an existing project
uv run layercut path\to\project.lcut.json
```

### Run Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Space` | Play / Pause preview |
| `Left` / `Right` | Step playhead backward / forward 1 frame |
| `S` | Split selected clip at playhead |
| `K` | Add or update Animation Pin at playhead |
| `T` | Add on-video text overlay at playhead |
| `P` | Toggle Callout Pin placement mode |
| `M` | Add ruler marker at playhead |
| `[` / `]` | Jump to previous / next ruler marker |
| `Delete` / `Backspace` | Delete selected clip or callout |
| `Ctrl+C` / `Ctrl+V` / `Ctrl+D` | Copy / Paste / Duplicate selection |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `Ctrl+N` / `Ctrl+O` / `Ctrl+S` | New / Open / Save project (`Ctrl+Shift+S` Save As) |
| `Ctrl+E` | Open Export MP4 dialog |
| `Esc` | Cancel armed Callout Pin or Smart Tracking pick mode |

---

## Capturing Showcase Screenshots

Regenerate the PNGs in `docs/screenshots/` using a completely sandboxed temporary `%LOCALAPPDATA%` directory and synthetic PyAV/NumPy demo media (never touches live user projects, caches, or personal footage):

```powershell
.\.venv\Scripts\python.exe scripts\capture_screenshots.py
```

The script requires a live desktop OpenGL 3.3 Core session (do **not** set `QT_QPA_PLATFORM=offscreen`), captures via the desktop compositor rect grab, verifies file size (`> 15 KB`), overall variance, and `GLPreviewWidget` sub-rect pixel variance, and exits cleanly.
