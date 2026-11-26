# LayerCut — 720p / 1080p Multi-Layer Video Editor (v1 Spec)

## Target Platform & Stack
- **OS:** Windows 11 desktop (packaging-ready for PyInstaller `--onedir`)
- **UI:** Python 3.11+ and PySide6 (dark theme)
- **Decode & Preview:** PyAV (`av`) for proxy decoding + `QOpenGLWidget` (GLSL fragment shaders) for real-time layer blending
- **Export:** Local `ffmpeg` (`filter_complex`) with automatic `h264_nvenc` detection and `libx264` CPU fallback
- **Project Format:** Human-readable JSON (`.lcut.json`)

## Canvas & Export Presets
- **16:9 720p HD:** `1280x720` at `30 fps` or `60 fps` (H.264 + AAC 48kHz)
- **16:9 1080p Full HD:** `1920x1080` at `30 fps` or `60 fps` (H.264 + AAC 48kHz)
- **9:16 720p Vertical HD:** `720x1280` at `30 fps` or `60 fps` (H.264 + AAC 48kHz)
- **9:16 1080p Vertical Full HD:** `1080x1920` at `30 fps` or `60 fps` (H.264 + AAC 48kHz)
- Preview runs dynamically at aspect-matched `540p`-class proxy dimensions (`960x540` for `16:9`, `540x960` for `9:16`) with automatic `displaymatrix` rotation parity; export always renders from original source media at full preset resolution.

## Core v1 Features
1. **Multi-Track Timeline:** Up to 4 video/image tracks (`V1` bottom to `V4` top) + 2 audio tracks (`A1`–`A2`) with background downsampled audio waveforms.
2. **Media Import:** `.mp4`, `.mov`, `.mkv`, `.png`, `.jpg`, `.wav`, `.mp3` with `ffprobe` metadata extraction (including `displaymatrix` phone rotation normalization).
3. **Timeline Editing:** Drag clips horizontally across time or vertically across tracks, trim start/end edges, split clip at playhead, delete clip, zoom timeline in/out.
4. **Synced Preview Playback:** Off-thread 48kHz stereo audio mixing via PyAV into `QAudioSink` synchronized with the Program Monitor playhead.
5. **Per-Clip Blending & Transform:**
   - **Blend Modes:** `normal`, `multiply`, `screen`, `overlay`, `add`, `darken`, `lighten`, `difference`
   - **Opacity:** `0.0` to `1.0` (0%–100%)
   - **Transform:** Scale (`%`), X/Y offset (`px`) relative to canvas center, plus one-click `Fill Frame` and `Reset Fit`
6. **Background Export:** Non-blocking export dialog with live FFmpeg progress bar, elapsed time, and safe Cancel button.

## Explicit Out of Scope for v1
- Keyframe animation curves, Bézier easing, or motion tracking
- Chroma key / green screen, LUTs, or color grading wheels
- Complex audio VST plugins or multi-band EQ
- Hardware timeline caching across multiple GPUs