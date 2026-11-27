# Workspace Architecture & Coding Rules

1. **Strict Model/View Separation:**
   - All timeline state lives in pure-Python dataclasses (`src/layercut/core/`). Never import `PySide6` inside `core/` or `render/`.
   - Never calculate pixel-to-seconds math inside Qt mouse handlers; route all conversions through one `TimelineScale` helper.
2. **Packaging-Safe Paths from Day 1:**
   - Centralize path lookups in `src/layercut/paths.py` separating bundled read-only assets (`sys._MEIPASS` when frozen) from writable user/cache/proxy data (`%LOCALAPPDATA%\LayerCut`).
3. **Windows Subprocess Hygiene:**
   - Every `ffmpeg` and `ffprobe` subprocess call on Windows MUST pass `creationflags=subprocess.CREATE_NO_WINDOW` so no black console flashes from the GUI.
   - Never run FFmpeg, FFprobe, or frame decoding on the Qt main UI thread; use `QThread` / `QThreadPool` workers with cancellation flags.
4. **Preview-to-Export Blend Parity:**
   - Keep blend mode names in a single `BlendMode` enum shared by the project schema, GLSL shaders, and FFmpeg `filter_complex` builder.
5. **Deterministic Tests:**
   - Generate tiny synthetic test clips via FFmpeg (`testsrc2` / color sources) inside pytest temp directories—never commit binary media files to the repo.
6. **PySide6 `QComboBox` `StrEnum` Marshaling:**
   - `QComboBox.itemData()` / `currentData()` marshals bare `StrEnum` values into plain `str`—store `.value` strings (or primitive tuples such as `(preset.value, fps)`) in `addItem()` and explicitly reconstruct the enum (`BlendMode(raw)`, `ResolutionPreset(raw)`) on read.
7. **`QSignalBlocker` Scope Safety:**
   - Keep `QSignalBlocker` instances bound to local variables for the full scope of widget updates—never delete blockers before widget setters complete.
8. **`1280x720` Window Height Budget:**
   - Keep `MainWindow.minimumSizeHint().height() <= 700` (using `QScrollArea` in Inspector and scrollable track lanes in `TimelineWidget`) so controls are never pushed off-screen on Windows 11 DPI-scaled displays. Enforce this in `test_ui_smoke.py`.

9. **PySide6 GLSL Float Uniforms:**
   - Never pass scalar `float` via `QOpenGLShaderProgram.setUniformValue(int, float)` in PySide6 6.12; always pack scalar shader parameters into `vec2` / `QVector2D` or `vec4` / `QVector4D` and assert `glGetError() == 0` in tests.
10. **VFR Muxing & Windows File Locks:**
   - Always configure PyAV encoders with `Fraction(1, 90000)` timebase + monotonic PTS for VFR footage, and close containers/file handles *before* calling `.unlink()` on `.part` files on Windows.