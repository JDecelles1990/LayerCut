"""Native PySide6 OpenGL 3.3 Core multi-layer compositor, CPU canvas, and async decode worker."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PySide6.QtCore import QSize, Qt, QThread, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QOffscreenSurface,
    QOpenGLContext,
    QPainter,
    QSurfaceFormat,
    QVector2D,
)
from PySide6.QtOpenGL import (
    QOpenGLFramebufferObject,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLTexture,
    QOpenGLVertexArrayObject,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from layercut.core.media_probe import MediaInfo
from layercut.core.models import Project
from layercut.preview.compositor import (
    BLEND_MODE_GLSL_IDS,
    LayerFrame,
    composite_layers_cpu,
    compute_layer_placement,
    compute_preview_render_size,
)
from layercut.preview.proxy_decoder import ProxyDecoder

_GL_TEXTURE_2D = 0x0DE1
_GL_TEXTURE0 = 0x84C0
_GL_TEXTURE_MAG_FILTER = 0x2800
_GL_TEXTURE_MIN_FILTER = 0x2801
_GL_TEXTURE_WRAP_S = 0x2802
_GL_TEXTURE_WRAP_T = 0x2803
_GL_LINEAR = 0x2601
_GL_CLAMP_TO_EDGE = 0x812F
_GL_TRIANGLES = 0x0004
_GL_COLOR_BUFFER_BIT = 0x4000
_GL_DEPTH_TEST = 0x0B71
_GL_BLEND = 0x0BE2
_GL_FRAMEBUFFER = 0x8D40

_VERTEX_SHADER_SRC = """#version 330 core
out vec2 v_uv;
void main() {
    vec2 pos = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    v_uv = pos;
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
"""

_COMPOSITE_FRAGMENT_SRC = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_base_tex;
uniform sampler2D u_top_tex;
uniform int u_blend_mode;
uniform vec2 u_opacity_vec;
uniform vec2 u_rect_min;
uniform vec2 u_rect_size;

vec3 blend_rgb(vec3 base_c, vec3 top_c, int mode) {
    if (mode == 1) {
        return base_c * top_c;
    } else if (mode == 2) {
        return 1.0 - (1.0 - base_c) * (1.0 - top_c);
    } else if (mode == 3) {
        vec3 lo = 2.0 * base_c * top_c;
        vec3 hi = 1.0 - 2.0 * (1.0 - base_c) * (1.0 - top_c);
        return mix(lo, hi, step(0.5, base_c));
    } else if (mode == 4) {
        return min(base_c + top_c, vec3(1.0));
    } else if (mode == 5) {
        return min(base_c, top_c);
    } else if (mode == 6) {
        return max(base_c, top_c);
    } else if (mode == 7) {
        return abs(base_c - top_c);
    }
    return top_c;
}

void main() {
    vec4 base = texture(u_base_tex, v_uv);
    vec2 canvas_td = vec2(v_uv.x, 1.0 - v_uv.y);
    vec2 clip_uv = (canvas_td - u_rect_min) / max(u_rect_size, vec2(1e-6));
    if (clip_uv.x < 0.0 || clip_uv.x > 1.0 || clip_uv.y < 0.0 || clip_uv.y > 1.0) {
        fragColor = vec4(base.rgb, 1.0);
        return;
    }

    vec4 top = texture(u_top_tex, clip_uv);
    float alpha = clamp(top.a * u_opacity_vec.x, 0.0, 1.0);
    vec3 blended = clamp(blend_rgb(base.rgb, top.rgb, u_blend_mode), 0.0, 1.0);
    fragColor = vec4(mix(base.rgb, blended, alpha), 1.0);
}
"""

_BLIT_FRAGMENT_SRC = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_tex;
void main() {
    fragColor = texture(u_tex, v_uv);
}
"""


def opengl_33_surface_format() -> QSurfaceFormat:
    """Return the QSurfaceFormat configured for OpenGL 3.3 Core Profile."""
    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setSwapBehavior(QSurfaceFormat.SwapBehavior.DoubleBuffer)
    return fmt


def probe_opengl_33_available() -> bool:
    """Return True if an OpenGL 3.3+ context can be created and made current."""
    ctx = QOpenGLContext()
    ctx.setFormat(opengl_33_surface_format())
    if not ctx.create():
        return False

    surface = QOffscreenSurface()
    surface.setFormat(ctx.format())
    surface.create()
    try:
        if not surface.isValid() or not ctx.makeCurrent(surface):
            return False
        major, minor = ctx.format().version()
        return (major, minor) >= (3, 3)
    finally:
        ctx.doneCurrent()
        surface.destroy()


class GLCompositorRenderer:
    """Native PySide6 GLSL 330 Core ping-pong FBO multi-layer compositor."""

    def __init__(self) -> None:
        self._composite_prog: QOpenGLShaderProgram | None = None
        self._blit_prog: QOpenGLShaderProgram | None = None
        self._vao: QOpenGLVertexArrayObject | None = None
        self._fbo_a: QOpenGLFramebufferObject | None = None
        self._fbo_b: QOpenGLFramebufferObject | None = None
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def initialize(self) -> bool:
        """Compile GLSL 330 programs and initialize the empty VAO on the current context."""
        ctx = QOpenGLContext.currentContext()
        if ctx is None:
            return False
        major, minor = ctx.format().version()
        if (major, minor) < (3, 3):
            return False

        comp = QOpenGLShaderProgram()
        if not comp.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VERTEX_SHADER_SRC):
            return False
        if not comp.addShaderFromSourceCode(
            QOpenGLShader.ShaderTypeBit.Fragment, _COMPOSITE_FRAGMENT_SRC
        ):
            return False
        if not comp.link():
            return False

        blit = QOpenGLShaderProgram()
        if not blit.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VERTEX_SHADER_SRC):
            return False
        if not blit.addShaderFromSourceCode(
            QOpenGLShader.ShaderTypeBit.Fragment, _BLIT_FRAGMENT_SRC
        ):
            return False
        if not blit.link():
            return False

        vao = QOpenGLVertexArrayObject()
        if not vao.create():
            return False

        self._composite_prog = comp
        self._blit_prog = blit
        self._vao = vao
        self._initialized = True
        return True

    def _ensure_fbos(self, width: int, height: int) -> None:
        w = max(2, int(width))
        h = max(2, int(height))
        if (
            self._fbo_a is None
            or self._fbo_b is None
            or self._fbo_a.width() != w
            or self._fbo_a.height() != h
        ):
            self._fbo_a = QOpenGLFramebufferObject(w, h)
            self._fbo_b = QOpenGLFramebufferObject(w, h)

    def render_to_fbo(
        self,
        layers: Sequence[LayerFrame],
        canvas_size: tuple[int, int],
        render_size: tuple[int, int] = (960, 540),
    ) -> QOpenGLFramebufferObject | None:
        """Composite layers bottom-to-top into a ping-pong FBO and return the result FBO."""
        ctx = QOpenGLContext.currentContext()
        if (
            not self._initialized
            or ctx is None
            or self._composite_prog is None
            or self._vao is None
        ):
            return None

        gl = ctx.functions()
        render_w, render_h = max(2, int(render_size[0])), max(2, int(render_size[1]))
        canvas_w, canvas_h = max(1, int(canvas_size[0])), max(1, int(canvas_size[1]))
        self._ensure_fbos(render_w, render_h)
        assert self._fbo_a is not None and self._fbo_b is not None

        gl.glDisable(_GL_DEPTH_TEST)
        gl.glDisable(_GL_BLEND)

        self._fbo_a.bind()
        gl.glViewport(0, 0, render_w, render_h)
        gl.glClearColor(0.0, 0.0, 0.0, 1.0)
        gl.glClear(_GL_COLOR_BUFFER_BIT)
        self._fbo_a.release()

        for layer in layers:
            if layer.opacity <= 0.0 or layer.rgba.size == 0:
                continue

            rgba = np.ascontiguousarray(layer.rgba, dtype=np.uint8)
            src_h, src_w = rgba.shape[:2]
            qimg = QImage(
                rgba.data,
                src_w,
                src_h,
                src_w * 4,
                QImage.Format.Format_RGBA8888,
            )
            tex = QOpenGLTexture(qimg, QOpenGLTexture.MipMapGeneration.DontGenerateMipMaps)
            tex.setMinMagFilters(QOpenGLTexture.Filter.Linear, QOpenGLTexture.Filter.Linear)
            tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)

            placement = compute_layer_placement(
                src_w,
                src_h,
                canvas_w,
                canvas_h,
                layer.transform,
                fit_to_canvas=layer.fit_to_canvas,
            )

            self._fbo_b.bind()
            gl.glViewport(0, 0, render_w, render_h)

            self._vao.bind()
            self._composite_prog.bind()

            gl.glActiveTexture(_GL_TEXTURE0)
            gl.glBindTexture(_GL_TEXTURE_2D, self._fbo_a.texture())
            gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_MIN_FILTER, _GL_LINEAR)
            gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_MAG_FILTER, _GL_LINEAR)
            gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_WRAP_S, _GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_WRAP_T, _GL_CLAMP_TO_EDGE)

            tex.bind(1)

            self._composite_prog.setUniformValue(
                self._composite_prog.uniformLocation("u_base_tex"), 0
            )
            self._composite_prog.setUniformValue(
                self._composite_prog.uniformLocation("u_top_tex"), 1
            )
            self._composite_prog.setUniformValue(
                self._composite_prog.uniformLocation("u_blend_mode"),
                int(BLEND_MODE_GLSL_IDS[layer.blend_mode]),
            )
            self._composite_prog.setUniformValue(
                self._composite_prog.uniformLocation("u_opacity_vec"),
                QVector2D(float(layer.opacity), 0.0),
            )
            self._composite_prog.setUniformValue(
                self._composite_prog.uniformLocation("u_rect_min"),
                QVector2D(placement.u0, placement.v0),
            )
            self._composite_prog.setUniformValue(
                self._composite_prog.uniformLocation("u_rect_size"),
                QVector2D(placement.u_size, placement.v_size),
            )

            gl.glDrawArrays(_GL_TRIANGLES, 0, 3)

            tex.release(1)
            gl.glActiveTexture(_GL_TEXTURE0)
            gl.glBindTexture(_GL_TEXTURE_2D, 0)
            self._composite_prog.release()
            self._vao.release()
            self._fbo_b.release()

            tex.destroy()
            self._fbo_a, self._fbo_b = self._fbo_b, self._fbo_a

        return self._fbo_a

    def blit_fbo_to_viewport(
        self,
        fbo: QOpenGLFramebufferObject,
        default_fbo: int,
        vp_w: int,
        vp_h: int,
        aspect_w: int,
        aspect_h: int,
    ) -> None:
        """Blit the composited FBO letterboxed/pillarboxed into default_fbo."""
        ctx = QOpenGLContext.currentContext()
        if ctx is None or self._blit_prog is None or self._vao is None:
            return

        gl = ctx.functions()
        gl.glBindFramebuffer(_GL_FRAMEBUFFER, default_fbo)
        gl.glViewport(0, 0, max(1, vp_w), max(1, vp_h))
        gl.glClearColor(0.05, 0.06, 0.08, 1.0)
        gl.glClear(_GL_COLOR_BUFFER_BIT)

        target_aspect = max(1, aspect_w) / float(max(1, aspect_h))
        vp_aspect = max(1, vp_w) / float(max(1, vp_h))
        if vp_aspect > target_aspect:
            draw_h = vp_h
            draw_w = max(1, int(round(draw_h * target_aspect)))
        else:
            draw_w = vp_w
            draw_h = max(1, int(round(draw_w / target_aspect)))
        vx = (vp_w - draw_w) // 2
        vy = (vp_h - draw_h) // 2

        gl.glViewport(vx, vy, draw_w, draw_h)
        self._vao.bind()
        self._blit_prog.bind()
        gl.glActiveTexture(_GL_TEXTURE0)
        gl.glBindTexture(_GL_TEXTURE_2D, fbo.texture())
        gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_MIN_FILTER, _GL_LINEAR)
        gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_MAG_FILTER, _GL_LINEAR)
        gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_WRAP_S, _GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_WRAP_T, _GL_CLAMP_TO_EDGE)
        self._blit_prog.setUniformValue(self._blit_prog.uniformLocation("u_tex"), 0)
        gl.glDrawArrays(_GL_TRIANGLES, 0, 3)
        gl.glBindTexture(_GL_TEXTURE_2D, 0)
        self._blit_prog.release()
        self._vao.release()

    @staticmethod
    def readback_rgba(fbo: QOpenGLFramebufferObject) -> np.ndarray:
        """Read back an FBO into a top-down HxWx4 uint8 NumPy RGBA array."""
        qimg = fbo.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        w = qimg.width()
        h = qimg.height()
        bpl = qimg.bytesPerLine()
        raw = np.frombuffer(qimg.constBits(), dtype=np.uint8, count=h * bpl)
        return raw.reshape(h, bpl)[:, : w * 4].reshape(h, w, 4).copy()

    def cleanup(self) -> None:
        """Release FBOs, VAO, and GLSL shader programs on the active GL context."""
        self._fbo_a = None
        self._fbo_b = None
        if self._vao is not None:
            if self._vao.isCreated():
                self._vao.destroy()
            self._vao = None
        if self._composite_prog is not None:
            self._composite_prog.removeAllShaders()
            self._composite_prog = None
        if self._blit_prog is not None:
            self._blit_prog.removeAllShaders()
            self._blit_prog = None
        self._initialized = False


class GLPreviewWidget(QOpenGLWidget):
    """QOpenGLWidget running the GLSL 330 multi-layer compositor."""

    glFailed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFormat(opengl_33_surface_format())
        self.setMinimumSize(QSize(320, 180))
        self._renderer = GLCompositorRenderer()
        self._layers: list[LayerFrame] = []
        self._canvas_size: tuple[int, int] = (1280, 720)
        self._cleanup_connected = False
        self._cleaned_up = False

    def set_frame_layers(
        self,
        layers: Sequence[LayerFrame],
        canvas_size: tuple[int, int],
    ) -> None:
        """Update layers for the next GPU composite pass and schedule repaint."""
        self._layers = list(layers)
        self._canvas_size = canvas_size
        self.update()

    def initializeGL(self) -> None:
        ctx = self.context()
        if ctx is not None and not self._cleanup_connected:
            ctx.aboutToBeDestroyed.connect(self._on_context_about_to_be_destroyed)
            self._cleanup_connected = True
        self._cleaned_up = False
        if not self._renderer.initialize():
            self.glFailed.emit("OpenGL 3.3 Core shaders unavailable")

    def paintGL(self) -> None:
        if not self._renderer.is_initialized:
            return
        dpr = max(1.0, float(self.devicePixelRatioF()))
        vp_w = max(1, int(round(self.width() * dpr)))
        vp_h = max(1, int(round(self.height() * dpr)))
        render_size = compute_preview_render_size(self._canvas_size)
        fbo = self._renderer.render_to_fbo(
            self._layers,
            self._canvas_size,
            render_size=render_size,
        )
        if fbo is not None:
            self._renderer.blit_fbo_to_viewport(
                fbo,
                self.defaultFramebufferObject(),
                vp_w,
                vp_h,
                self._canvas_size[0],
                self._canvas_size[1],
            )

    def _on_context_about_to_be_destroyed(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True
        ctx = self.context()
        if ctx is not None and ctx.isValid():
            self.makeCurrent()
            try:
                self._renderer.cleanup()
            finally:
                self.doneCurrent()
        else:
            self._renderer.cleanup()


class CpuPreviewCanvas(QWidget):
    """Lightweight QWidget CPU/NumPy fallback canvas when OpenGL 3.3 is unavailable."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(QSize(320, 180))
        self._image: QImage | None = None
        self._canvas_size: tuple[int, int] = (1280, 720)

    def set_composited_rgba(self, rgba: np.ndarray, canvas_size: tuple[int, int]) -> None:
        """Display an already-composited HxWx4 RGBA frame."""
        arr = np.ascontiguousarray(rgba, dtype=np.uint8)
        h, w = arr.shape[:2]
        self._image = QImage(arr.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
        self._canvas_size = canvas_size
        self.update()

    def set_frame_layers(
        self,
        layers: Sequence[LayerFrame],
        canvas_size: tuple[int, int],
    ) -> None:
        """Composite layers via NumPy CPU path and repaint."""
        render_size = compute_preview_render_size(canvas_size)
        rgba = composite_layers_cpu(layers, canvas_size, render_size=render_size)
        self.set_composited_rgba(rgba, canvas_size)

    def paintEvent(self, event: Any) -> None:
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0d0f14"))
        if self._image is None or self._image.isNull():
            return

        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        cw, ch = max(1, self._canvas_size[0]), max(1, self._canvas_size[1])
        target_aspect = cw / float(ch)
        vp_w, vp_h = max(1, self.width()), max(1, self.height())
        vp_aspect = vp_w / float(vp_h)
        if vp_aspect > target_aspect:
            draw_h = vp_h
            draw_w = max(1, int(round(draw_h * target_aspect)))
        else:
            draw_w = vp_w
            draw_h = max(1, int(round(draw_w / target_aspect)))
        x = (vp_w - draw_w) // 2
        y = (vp_h - draw_h) // 2
        painter.drawImage(
            self.rect().adjusted(x, y, -(vp_w - x - draw_w), -(vp_h - y - draw_h)),
            self._image,
        )


class PreviewDecodeWorker(QThread):
    """Single-slot coalescing worker decoding <=540p preview frames off the UI thread."""

    frameReady = Signal(int, object, tuple, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._decoder = ProxyDecoder(max_height=540, use_disk_cache=True)
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._cancel_current = threading.Event()
        self._pending: tuple[int, Project, float, dict[str, MediaInfo], bool, tuple[LayerFrame, ...]] | None = None

    def request_render(
        self,
        generation_id: int,
        project_snapshot: Project,
        timestamp_sec: float,
        media_catalog: Mapping[str, MediaInfo],
        *,
        use_cpu_composite: bool = False,
        extra_top_layers: Sequence[LayerFrame] = (),
    ) -> None:
        """Schedule a frame decode, coalescing any superseded unstarted request."""
        with self._lock:
            self._pending = (
                generation_id,
                project_snapshot,
                float(timestamp_sec),
                dict(media_catalog),
                bool(use_cpu_composite),
                tuple(extra_top_layers),
            )
            self._cancel_current.set()
            self._wake.set()

    def run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(0.25)
            if self._stop.is_set():
                break

            with self._lock:
                job = self._pending
                self._pending = None
                self._cancel_current.clear()
                self._wake.clear()

            if job is None:
                continue

            gen_id, project_snap, ts, catalog, use_cpu, extra_top_layers = job
            layers = self._decoder.decode_project_layers(
                project_snap,
                ts,
                media_catalog=catalog,
                cancel_event=self._cancel_current,
            )
            if self._stop.is_set() or self._cancel_current.is_set():
                continue

            if extra_top_layers:
                layers.extend(extra_top_layers)

            canvas_size = project_snap.resolution.dimensions
            render_size = compute_preview_render_size(canvas_size)
            cpu_rgba = (
                composite_layers_cpu(layers, canvas_size, render_size=render_size)
                if use_cpu
                else None
            )
            if not self._stop.is_set() and not self._cancel_current.is_set():
                self.frameReady.emit(gen_id, layers, canvas_size, cpu_rgba)

    def shutdown(self) -> None:
        """Stop the decode loop, wait for exit, and close open PyAV containers."""
        self._stop.set()
        self._cancel_current.set()
        self._wake.set()
        self.wait(3000)
        self._decoder.close()
