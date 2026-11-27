"""Native PySide6 OpenGL 3.3 Core multi-layer compositor, CPU canvas, and async decode worker."""

from __future__ import annotations

import math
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
    QVector3D,
    QVector4D,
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
    compute_glitch_bucket,
    compute_layer_placement,
    compute_preview_render_size,
    parse_hex_rgb_norm,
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

_MATTE_PLACE_FRAGMENT_SRC = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_top_tex;
uniform sampler2D u_matte_tex;
uniform vec2 u_rect_min;
uniform vec2 u_rect_size;
uniform vec2 u_matte_params;

void main() {
    vec2 canvas_td = vec2(v_uv.x, 1.0 - v_uv.y);
    vec2 clip_uv = (canvas_td - u_rect_min) / max(u_rect_size, vec2(1e-6));
    if (clip_uv.x < 0.0 || clip_uv.x > 1.0 || clip_uv.y < 0.0 || clip_uv.y > 1.0) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    float src_a = texture(u_top_tex, clip_uv).a;
    float m = texture(u_matte_tex, clip_uv).r;
    float subj_a = clamp((m - u_matte_params.x) * 5.0, 0.0, 1.0) * src_a;
    fragColor = vec4(subj_a, subj_a, subj_a, 1.0);
}
"""

_DILATE_3X3_FRAGMENT_SRC = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_mask_tex;
uniform vec2 u_texel_size;
uniform int u_cross_only;

void main() {
    vec2 uv_min = 0.5 * u_texel_size;
    vec2 uv_max = vec2(1.0) - uv_min;
    float m = texture(u_mask_tex, clamp(v_uv, uv_min, uv_max)).r;
    m = max(m, texture(u_mask_tex, clamp(v_uv + vec2(-u_texel_size.x, 0.0), uv_min, uv_max)).r);
    m = max(m, texture(u_mask_tex, clamp(v_uv + vec2( u_texel_size.x, 0.0), uv_min, uv_max)).r);
    m = max(m, texture(u_mask_tex, clamp(v_uv + vec2(0.0, -u_texel_size.y), uv_min, uv_max)).r);
    m = max(m, texture(u_mask_tex, clamp(v_uv + vec2(0.0,  u_texel_size.y), uv_min, uv_max)).r);
    if (u_cross_only == 0) {
        m = max(m, texture(u_mask_tex, clamp(v_uv + vec2(-u_texel_size.x, -u_texel_size.y), uv_min, uv_max)).r);
        m = max(m, texture(u_mask_tex, clamp(v_uv + vec2( u_texel_size.x, -u_texel_size.y), uv_min, uv_max)).r);
        m = max(m, texture(u_mask_tex, clamp(v_uv + vec2(-u_texel_size.x,  u_texel_size.y), uv_min, uv_max)).r);
        m = max(m, texture(u_mask_tex, clamp(v_uv + vec2( u_texel_size.x,  u_texel_size.y), uv_min, uv_max)).r);
    }
    fragColor = vec4(m, m, m, 1.0);
}
"""

_BLUR_1D_FRAGMENT_SRC = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_mask_tex;
uniform vec2 u_step_uv;
uniform int u_radius;
uniform vec2 u_blur_params;

void main() {
    vec2 uv_min = 0.5 * abs(u_step_uv);
    vec2 uv_max = vec2(1.0) - uv_min;
    float sigma = u_blur_params.x;
    float s2 = max(1e-4, sigma * sigma);
    float sum_w = 0.0;
    float sum_v = 0.0;
    for (int i = -48; i <= 48; ++i) {
        if (abs(i) > u_radius) {
            continue;
        }
        float fi = float(i);
        float w = exp(-0.5 * fi * fi / s2);
        vec2 sample_uv = clamp(v_uv + fi * u_step_uv, uv_min, uv_max);
        sum_v += texture(u_mask_tex, sample_uv).r * w;
        sum_w += w;
    }
    float v = sum_v / max(sum_w, 1e-6);
    fragColor = vec4(v, v, v, 1.0);
}
"""

_COMPOSITE_FRAGMENT_SRC = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_base_tex;
uniform sampler2D u_top_tex;
uniform sampler2D u_subj_tex;
uniform sampler2D u_rim_tex;
uniform sampler2D u_glow_tex;
uniform int u_blend_mode;
uniform int u_cutout_mode;
uniform vec2 u_opacity_vec;
uniform vec2 u_rect_min;
uniform vec2 u_rect_size;
uniform vec3 u_outline_color;
uniform vec4 u_outline_params;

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
    bool in_bounds = (clip_uv.x >= 0.0 && clip_uv.x <= 1.0 && clip_uv.y >= 0.0 && clip_uv.y <= 1.0);

    if (u_cutout_mode < 2) {
        if (!in_bounds) {
            fragColor = vec4(base.rgb, 1.0);
            return;
        }
        vec4 top = texture(u_top_tex, clip_uv);
        float subj_a = top.a;
        if (u_cutout_mode == 1) {
            float m = texture(u_subj_tex, clip_uv).r;
            subj_a *= clamp((m - u_outline_params.w) * 5.0, 0.0, 1.0);
        }
        float alpha = clamp(subj_a * u_opacity_vec.x, 0.0, 1.0);
        vec3 blended = clamp(blend_rgb(base.rgb, top.rgb, u_blend_mode), 0.0, 1.0);
        fragColor = vec4(mix(base.rgb, blended, alpha), 1.0);
        return;
    }

    vec4 top = in_bounds ? texture(u_top_tex, clip_uv) : vec4(0.0);
    float subj_a = texture(u_subj_tex, v_uv).r;
    float rim = texture(u_rim_tex, v_uv).r;
    float glow = (u_outline_params.y > 0.5) ? texture(u_glow_tex, v_uv).r : 0.0;
    float outline_raw = clamp(rim + glow * 0.85 * (1.0 - rim), 0.0, 1.0);
    float outline_a = outline_raw * u_outline_params.x;
    float bg_a = (u_outline_params.z > 0.5) ? 0.0 : top.a;

    float a1 = outline_a + bg_a * (1.0 - outline_a);
    vec3 c1_premul = u_outline_color * outline_a + top.rgb * (bg_a * (1.0 - outline_a));
    float layer_a = subj_a + a1 * (1.0 - subj_a);
    vec3 layer_premul = top.rgb * subj_a + c1_premul * (1.0 - subj_a);
    vec3 layer_rgb = layer_premul / max(layer_a, 1e-6);

    float alpha = clamp(layer_a * u_opacity_vec.x, 0.0, 1.0);
    vec3 blended = clamp(blend_rgb(base.rgb, layer_rgb, u_blend_mode), 0.0, 1.0);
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

_COLOR_GRADE_FRAGMENT_SRC = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_src_tex;
uniform vec4 u_color_params;

void main() {
    vec4 src = texture(u_src_tex, v_uv);
    vec3 rgb = clamp((src.rgb * u_color_params.x - vec3(0.5)) * u_color_params.y + vec3(0.5), 0.0, 1.0);
    float luma = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
    rgb = clamp(mix(vec3(luma), rgb, u_color_params.z), 0.0, 1.0);
    if (u_color_params.w > 1e-6) {
        float rad = length((v_uv - vec2(0.5)) * 2.0);
        float vig = 1.0 - u_color_params.w * smoothstep(0.35, 1.25, rad);
        rgb = clamp(rgb * vig, 0.0, 1.0);
    }
    fragColor = vec4(rgb, src.a);
}
"""

_RGB_SPLIT_FRAGMENT_SRC = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_src_tex;
uniform vec4 u_split_params;

void main() {
    float min_x = u_split_params.y;
    float max_x = u_split_params.z;
    float r = texture(u_src_tex, vec2(clamp(v_uv.x - u_split_params.x, min_x, max_x), v_uv.y)).r;
    vec4 ga = texture(u_src_tex, vec2(clamp(v_uv.x, min_x, max_x), v_uv.y));
    float b = texture(u_src_tex, vec2(clamp(v_uv.x + u_split_params.x, min_x, max_x), v_uv.y)).b;
    fragColor = vec4(r, ga.g, b, ga.a);
}
"""

_ZOOM_BLUR_FRAGMENT_SRC = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_src_tex;
uniform vec4 u_zoom_params;

void main() {
    vec2 uv_min = u_zoom_params.yz;
    vec2 uv_max = vec2(1.0) - uv_min;
    vec4 acc = vec4(0.0);
    for (int i = 0; i < 7; ++i) {
        float s_i = u_zoom_params.x * (float(i) / 6.0);
        vec2 uv_i = clamp(vec2(0.5) + (v_uv - vec2(0.5)) * (1.0 - s_i), uv_min, uv_max);
        acc += texture(u_src_tex, uv_i);
    }
    fragColor = clamp(acc / 7.0, 0.0, 1.0);
}
"""

_GLITCH_FRAGMENT_SRC = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_src_tex;
uniform vec4 u_glitch_params;

void main() {
    float g = u_glitch_params.x;
    float b = u_glitch_params.y;
    float w = max(1.0, u_glitch_params.z);
    float band_idx = min(15.0, floor(v_uv.y * 16.0));
    float h1 = sin(b * 1.73 + band_idx * 2.17);
    float h2 = sin(b * 2.91 - band_idx * 1.37 + 1.1);
    float act = step(0.45, abs(h2));
    float bdx = round(g * 0.045 * w * h1 * act);
    float cdx = round(g * 0.015 * w * (0.5 + 0.5 * abs(sin(b * 2.31))));

    float sh_r = clamp(bdx - cdx, -127.0, 127.0) / w;
    float sh_g = clamp(bdx, -127.0, 127.0) / w;
    float sh_b = clamp(bdx + cdx, -127.0, 127.0) / w;

    float min_x = 0.5 / w;
    float max_x = 1.0 - min_x;
    float r = texture(u_src_tex, vec2(clamp(v_uv.x + sh_r, min_x, max_x), v_uv.y)).r;
    vec4 ga = texture(u_src_tex, vec2(clamp(v_uv.x + sh_g, min_x, max_x), v_uv.y));
    float bl = texture(u_src_tex, vec2(clamp(v_uv.x + sh_b, min_x, max_x), v_uv.y)).b;

    float scan = 1.0 - (0.15 * g) * (0.5 + 0.5 * sin(v_uv.y * 90.0 * 6.2831853));
    fragColor = vec4(clamp(vec3(r, ga.g, bl) * scan, 0.0, 1.0), ga.a);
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
        self._matte_place_prog: QOpenGLShaderProgram | None = None
        self._dilate_prog: QOpenGLShaderProgram | None = None
        self._blur_prog: QOpenGLShaderProgram | None = None
        self._color_grade_prog: QOpenGLShaderProgram | None = None
        self._rgb_split_prog: QOpenGLShaderProgram | None = None
        self._zoom_blur_prog: QOpenGLShaderProgram | None = None
        self._glitch_prog: QOpenGLShaderProgram | None = None
        self._vao: QOpenGLVertexArrayObject | None = None
        self._fbo_a: QOpenGLFramebufferObject | None = None
        self._fbo_b: QOpenGLFramebufferObject | None = None
        self._subj_fbo: QOpenGLFramebufferObject | None = None
        self._rim_fbo: QOpenGLFramebufferObject | None = None
        self._glow_fbo: QOpenGLFramebufferObject | None = None
        self._aux_fbo_a: QOpenGLFramebufferObject | None = None
        self._aux_fbo_b: QOpenGLFramebufferObject | None = None
        self._fx_fbo_a: QOpenGLFramebufferObject | None = None
        self._fx_fbo_b: QOpenGLFramebufferObject | None = None
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @staticmethod
    def _compile_program(frag_src: str) -> QOpenGLShaderProgram | None:
        prog = QOpenGLShaderProgram()
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, _VERTEX_SHADER_SRC):
            return None
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, frag_src):
            return None
        if not prog.link():
            return None
        return prog

    @staticmethod
    def _bind_fbo_tex_clamped(gl: Any, unit: int, tex_id: int) -> None:
        gl.glActiveTexture(_GL_TEXTURE0 + unit)
        gl.glBindTexture(_GL_TEXTURE_2D, tex_id)
        gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_MIN_FILTER, _GL_LINEAR)
        gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_MAG_FILTER, _GL_LINEAR)
        gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_WRAP_S, _GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_WRAP_T, _GL_CLAMP_TO_EDGE)

    def initialize(self) -> bool:
        """Compile GLSL 330 programs and initialize the empty VAO on the current context."""
        ctx = QOpenGLContext.currentContext()
        if ctx is None:
            return False
        major, minor = ctx.format().version()
        if (major, minor) < (3, 3):
            return False

        comp = self._compile_program(_COMPOSITE_FRAGMENT_SRC)
        blit = self._compile_program(_BLIT_FRAGMENT_SRC)
        matte_place = self._compile_program(_MATTE_PLACE_FRAGMENT_SRC)
        dilate = self._compile_program(_DILATE_3X3_FRAGMENT_SRC)
        blur = self._compile_program(_BLUR_1D_FRAGMENT_SRC)
        color_grade = self._compile_program(_COLOR_GRADE_FRAGMENT_SRC)
        rgb_split = self._compile_program(_RGB_SPLIT_FRAGMENT_SRC)
        zoom_blur = self._compile_program(_ZOOM_BLUR_FRAGMENT_SRC)
        glitch = self._compile_program(_GLITCH_FRAGMENT_SRC)
        if not all((comp, blit, matte_place, dilate, blur, color_grade, rgb_split, zoom_blur, glitch)):
            return False

        vao = QOpenGLVertexArrayObject()
        if not vao.create():
            return False

        self._composite_prog = comp
        self._blit_prog = blit
        self._matte_place_prog = matte_place
        self._dilate_prog = dilate
        self._blur_prog = blur
        self._color_grade_prog = color_grade
        self._rgb_split_prog = rgb_split
        self._zoom_blur_prog = zoom_blur
        self._glitch_prog = glitch
        self._vao = vao
        self._initialized = True
        return True

    def _ensure_fbos(self, width: int, height: int) -> None:
        w = max(2, int(width))
        h = max(2, int(height))
        if (
            self._fbo_a is None
            or self._fbo_b is None
            or self._subj_fbo is None
            or self._rim_fbo is None
            or self._glow_fbo is None
            or self._aux_fbo_a is None
            or self._aux_fbo_b is None
            or self._fbo_a.width() != w
            or self._fbo_a.height() != h
        ):
            self._fbo_a = QOpenGLFramebufferObject(w, h)
            self._fbo_b = QOpenGLFramebufferObject(w, h)
            self._subj_fbo = QOpenGLFramebufferObject(w, h)
            self._rim_fbo = QOpenGLFramebufferObject(w, h)
            self._glow_fbo = QOpenGLFramebufferObject(w, h)
            self._aux_fbo_a = QOpenGLFramebufferObject(w, h)
            self._aux_fbo_b = QOpenGLFramebufferObject(w, h)
            self._fx_fbo_a = None
            self._fx_fbo_b = None

    def _ensure_fx_fbos(self, width: int, height: int) -> None:
        w = max(2, int(width))
        h = max(2, int(height))
        if (
            self._fx_fbo_a is None
            or self._fx_fbo_b is None
            or self._fx_fbo_a.width() != w
            or self._fx_fbo_a.height() != h
        ):
            self._fx_fbo_a = QOpenGLFramebufferObject(w, h)
            self._fx_fbo_b = QOpenGLFramebufferObject(w, h)

    def _run_fx_quad(
        self,
        gl: Any,
        prog: QOpenGLShaderProgram,
        src_tex_id: int,
        dst_fbo: QOpenGLFramebufferObject,
        w: int,
        h: int,
        uniform_name: str,
        uniform_vec4: QVector4D,
    ) -> None:
        assert self._vao is not None
        dst_fbo.bind()
        gl.glViewport(0, 0, w, h)
        self._vao.bind()
        prog.bind()
        self._bind_fbo_tex_clamped(gl, 0, src_tex_id)
        prog.setUniformValue(prog.uniformLocation("u_src_tex"), 0)
        prog.setUniformValue(prog.uniformLocation(uniform_name), uniform_vec4)
        gl.glDrawArrays(_GL_TRIANGLES, 0, 3)
        gl.glBindTexture(_GL_TEXTURE_2D, 0)
        prog.release()
        self._vao.release()
        dst_fbo.release()

    def _run_layer_fx_passes(
        self,
        gl: Any,
        src_tex_id: int,
        src_w: int,
        src_h: int,
        layer: LayerFrame,
    ) -> int:
        """Apply ColorGrade + VideoFx passes in clip texture space; no-op when identity."""
        cg = layer.color_grade
        fx = layer.video_fx
        if cg.is_identity and fx.is_identity:
            return src_tex_id

        self._ensure_fx_fbos(src_w, src_h)
        assert (
            self._fx_fbo_a is not None
            and self._fx_fbo_b is not None
            and self._color_grade_prog is not None
            and self._rgb_split_prog is not None
            and self._zoom_blur_prog is not None
            and self._glitch_prog is not None
        )

        cur_tex_id = src_tex_id
        dst_fbo = self._fx_fbo_a
        alt_fbo = self._fx_fbo_b

        def _swap_dst() -> None:
            nonlocal cur_tex_id, dst_fbo, alt_fbo
            cur_tex_id = dst_fbo.texture()
            dst_fbo, alt_fbo = alt_fbo, dst_fbo

        if not cg.is_identity:
            self._run_fx_quad(
                gl,
                self._color_grade_prog,
                cur_tex_id,
                dst_fbo,
                src_w,
                src_h,
                "u_color_params",
                QVector4D(
                    float(2.0 ** float(cg.exposure)),
                    float(cg.contrast),
                    float(cg.saturation),
                    float(cg.vignette),
                ),
            )
            _swap_dst()

        if fx.rgb_split > 1e-6:
            dx_px = min(255, max(0, int(round(float(fx.rgb_split) * 0.025 * src_w))))
            if dx_px > 0:
                min_x = 0.5 / float(max(1, src_w))
                self._run_fx_quad(
                    gl,
                    self._rgb_split_prog,
                    cur_tex_id,
                    dst_fbo,
                    src_w,
                    src_h,
                    "u_split_params",
                    QVector4D(
                        dx_px / float(max(1, src_w)),
                        min_x,
                        1.0 - min_x,
                        0.0,
                    ),
                )
                _swap_dst()

        if fx.zoom_blur > 1e-6:
            self._run_fx_quad(
                gl,
                self._zoom_blur_prog,
                cur_tex_id,
                dst_fbo,
                src_w,
                src_h,
                "u_zoom_params",
                QVector4D(
                    0.22 * float(fx.zoom_blur),
                    0.5 / float(max(1, src_w)),
                    0.5 / float(max(1, src_h)),
                    0.0,
                ),
            )
            _swap_dst()

        if fx.glitch > 1e-6:
            bucket_f = float(compute_glitch_bucket(layer.clip_time_sec))
            self._run_fx_quad(
                gl,
                self._glitch_prog,
                cur_tex_id,
                dst_fbo,
                src_w,
                src_h,
                "u_glitch_params",
                QVector4D(
                    float(fx.glitch),
                    bucket_f,
                    float(max(1, src_w)),
                    float(max(1, src_h)),
                ),
            )
            _swap_dst()

        return cur_tex_id

    def _run_blur_pass(
        self,
        gl: Any,
        src_fbo: QOpenGLFramebufferObject,
        dst_fbo: QOpenGLFramebufferObject,
        render_w: int,
        render_h: int,
        step_x: float,
        step_y: float,
        radius: int,
        sigma: float,
    ) -> None:
        assert self._blur_prog is not None and self._vao is not None
        dst_fbo.bind()
        gl.glViewport(0, 0, render_w, render_h)
        self._vao.bind()
        self._blur_prog.bind()
        self._bind_fbo_tex_clamped(gl, 0, src_fbo.texture())
        self._blur_prog.setUniformValue(self._blur_prog.uniformLocation("u_mask_tex"), 0)
        self._blur_prog.setUniformValue(
            self._blur_prog.uniformLocation("u_step_uv"),
            QVector2D(step_x, step_y),
        )
        self._blur_prog.setUniformValue(self._blur_prog.uniformLocation("u_radius"), int(radius))
        self._blur_prog.setUniformValue(
            self._blur_prog.uniformLocation("u_blur_params"),
            QVector2D(float(sigma), 0.0),
        )
        gl.glDrawArrays(_GL_TRIANGLES, 0, 3)
        gl.glBindTexture(_GL_TEXTURE_2D, 0)
        self._blur_prog.release()
        self._vao.release()
        dst_fbo.release()

    def _prepare_outline_fbos(
        self,
        gl: Any,
        top_tex_id: int,
        matte_tex: QOpenGLTexture,
        placement: Any,
        render_w: int,
        render_h: int,
        canvas_w: int,
        outline_thickness: int,
        outline_glow: int,
        matte_lo: float,
    ) -> bool:
        """Render subject mask, octagonal dilated rim, and optional glow into auxiliary FBOs."""
        assert (
            self._matte_place_prog is not None
            and self._dilate_prog is not None
            and self._blur_prog is not None
            and self._vao is not None
            and self._subj_fbo is not None
            and self._rim_fbo is not None
            and self._glow_fbo is not None
            and self._aux_fbo_a is not None
            and self._aux_fbo_b is not None
        )
        px_scale = render_w / float(max(1, canvas_w))
        rim_steps = max(1, int(round(outline_thickness * px_scale)))
        glow_sigma = (outline_glow * px_scale) * 0.5
        has_glow = glow_sigma > 0.05

        # 1) Place thresholded subject alpha onto full render_w x render_h FBO.
        self._subj_fbo.bind()
        gl.glViewport(0, 0, render_w, render_h)
        self._vao.bind()
        self._matte_place_prog.bind()
        self._bind_fbo_tex_clamped(gl, 0, top_tex_id)
        matte_tex.bind(1)
        self._matte_place_prog.setUniformValue(
            self._matte_place_prog.uniformLocation("u_top_tex"), 0
        )
        self._matte_place_prog.setUniformValue(
            self._matte_place_prog.uniformLocation("u_matte_tex"), 1
        )
        self._matte_place_prog.setUniformValue(
            self._matte_place_prog.uniformLocation("u_rect_min"),
            QVector2D(placement.u0, placement.v0),
        )
        self._matte_place_prog.setUniformValue(
            self._matte_place_prog.uniformLocation("u_rect_size"),
            QVector2D(placement.u_size, placement.v_size),
        )
        self._matte_place_prog.setUniformValue(
            self._matte_place_prog.uniformLocation("u_matte_params"),
            QVector2D(float(matte_lo), 0.0),
        )
        gl.glDrawArrays(_GL_TRIANGLES, 0, 3)
        matte_tex.release(1)
        gl.glActiveTexture(_GL_TEXTURE0)
        gl.glBindTexture(_GL_TEXTURE_2D, 0)
        self._matte_place_prog.release()
        self._vao.release()
        self._subj_fbo.release()

        # 2) Ping-pong octagonal 3x3 dilation steps.
        texel_x = 1.0 / float(render_w)
        texel_y = 1.0 / float(render_h)
        src_dil = self._subj_fbo
        dst_dil = self._aux_fbo_a
        alt_dil = self._aux_fbo_b
        for step_i in range(rim_steps):
            dst_dil.bind()
            gl.glViewport(0, 0, render_w, render_h)
            self._vao.bind()
            self._dilate_prog.bind()
            self._bind_fbo_tex_clamped(gl, 0, src_dil.texture())
            self._dilate_prog.setUniformValue(
                self._dilate_prog.uniformLocation("u_mask_tex"), 0
            )
            self._dilate_prog.setUniformValue(
                self._dilate_prog.uniformLocation("u_texel_size"),
                QVector2D(texel_x, texel_y),
            )
            self._dilate_prog.setUniformValue(
                self._dilate_prog.uniformLocation("u_cross_only"),
                1 if (step_i % 3) == 1 else 0,
            )
            gl.glDrawArrays(_GL_TRIANGLES, 0, 3)
            gl.glBindTexture(_GL_TEXTURE_2D, 0)
            self._dilate_prog.release()
            self._vao.release()
            dst_dil.release()
            src_dil = dst_dil
            dst_dil = alt_dil if dst_dil is self._aux_fbo_a else self._aux_fbo_a

        # 3) Anti-alias dilated rim (separable sigma = 0.85 -> radius 3) into _rim_fbo.
        aa_tmp = self._aux_fbo_b if src_dil is self._aux_fbo_a else self._aux_fbo_a
        self._run_blur_pass(gl, src_dil, aa_tmp, render_w, render_h, texel_x, 0.0, 3, 0.85)
        self._run_blur_pass(gl, aa_tmp, self._rim_fbo, render_w, render_h, 0.0, texel_y, 3, 0.85)

        # 4) Optional outer glow separable blur from _rim_fbo into _glow_fbo.
        if has_glow:
            glow_rad = min(48, max(1, int(math.ceil(3.0 * glow_sigma))))
            self._run_blur_pass(
                gl, self._rim_fbo, self._aux_fbo_a, render_w, render_h, texel_x, 0.0, glow_rad, glow_sigma
            )
            self._run_blur_pass(
                gl, self._aux_fbo_a, self._glow_fbo, render_w, render_h, 0.0, texel_y, glow_rad, glow_sigma
            )
        return has_glow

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

            top_tex_id = self._run_layer_fx_passes(gl, tex.textureId(), src_w, src_h, layer)

            placement = compute_layer_placement(
                src_w,
                src_h,
                canvas_w,
                canvas_h,
                layer.transform,
                fit_to_canvas=layer.fit_to_canvas,
            )

            cutout = layer.cutout
            cutout_active = (
                cutout is not None
                and cutout.enabled
                and layer.matte is not None
                and layer.matte.size > 0
                and (cutout.remove_background or cutout.outline_enabled)
            )
            matte_tex: QOpenGLTexture | None = None
            cutout_mode = 0
            has_glow = False
            outline_rgb = (0.0, 245.0 / 255.0, 1.0)
            outline_opacity = 1.0
            remove_bg = 1.0
            matte_lo = 0.4

            if cutout_active and cutout is not None and layer.matte is not None:
                m_gray = layer.matte[..., 0] if layer.matte.ndim == 3 else layer.matte
                m_rgba = np.ascontiguousarray(np.repeat(m_gray[..., None], 4, axis=2), dtype=np.uint8)
                mh, mw = m_rgba.shape[:2]
                m_qimg = QImage(m_rgba.data, mw, mh, mw * 4, QImage.Format.Format_RGBA8888)
                matte_tex = QOpenGLTexture(m_qimg, QOpenGLTexture.MipMapGeneration.DontGenerateMipMaps)
                matte_tex.setMinMagFilters(QOpenGLTexture.Filter.Linear, QOpenGLTexture.Filter.Linear)
                matte_tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)

                matte_lo = float(cutout.matte_threshold) - 0.1
                remove_bg = 1.0 if cutout.remove_background else 0.0
                if cutout.outline_enabled:
                    cutout_mode = 2
                    outline_rgb = parse_hex_rgb_norm(cutout.outline_color)
                    outline_opacity = float(cutout.outline_opacity)
                    has_glow = self._prepare_outline_fbos(
                        gl,
                        top_tex_id,
                        matte_tex,
                        placement,
                        render_w,
                        render_h,
                        canvas_w,
                        cutout.outline_thickness,
                        cutout.outline_glow,
                        matte_lo,
                    )
                elif cutout.remove_background:
                    cutout_mode = 1

            self._fbo_b.bind()
            gl.glViewport(0, 0, render_w, render_h)

            self._vao.bind()
            self._composite_prog.bind()

            self._bind_fbo_tex_clamped(gl, 0, self._fbo_a.texture())
            self._bind_fbo_tex_clamped(gl, 1, top_tex_id)
            if cutout_mode == 1 and matte_tex is not None:
                matte_tex.bind(2)
            elif cutout_mode == 2:
                assert (
                    self._subj_fbo is not None
                    and self._rim_fbo is not None
                    and self._glow_fbo is not None
                )
                self._bind_fbo_tex_clamped(gl, 2, self._subj_fbo.texture())
                self._bind_fbo_tex_clamped(gl, 3, self._rim_fbo.texture())
                self._bind_fbo_tex_clamped(gl, 4, self._glow_fbo.texture())

            self._composite_prog.setUniformValue(
                self._composite_prog.uniformLocation("u_base_tex"), 0
            )
            self._composite_prog.setUniformValue(
                self._composite_prog.uniformLocation("u_top_tex"), 1
            )
            self._composite_prog.setUniformValue(
                self._composite_prog.uniformLocation("u_subj_tex"), 2
            )
            self._composite_prog.setUniformValue(
                self._composite_prog.uniformLocation("u_rim_tex"), 3
            )
            self._composite_prog.setUniformValue(
                self._composite_prog.uniformLocation("u_glow_tex"), 4
            )
            self._composite_prog.setUniformValue(
                self._composite_prog.uniformLocation("u_blend_mode"),
                int(BLEND_MODE_GLSL_IDS[layer.blend_mode]),
            )
            self._composite_prog.setUniformValue(
                self._composite_prog.uniformLocation("u_cutout_mode"),
                int(cutout_mode),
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
            self._composite_prog.setUniformValue(
                self._composite_prog.uniformLocation("u_outline_color"),
                QVector3D(outline_rgb[0], outline_rgb[1], outline_rgb[2]),
            )
            self._composite_prog.setUniformValue(
                self._composite_prog.uniformLocation("u_outline_params"),
                QVector4D(
                    outline_opacity,
                    1.0 if has_glow else 0.0,
                    remove_bg,
                    matte_lo,
                ),
            )

            gl.glDrawArrays(_GL_TRIANGLES, 0, 3)

            if cutout_mode == 1 and matte_tex is not None:
                matte_tex.release(2)
            elif cutout_mode == 2:
                for unit in (4, 3, 2):
                    gl.glActiveTexture(_GL_TEXTURE0 + unit)
                    gl.glBindTexture(_GL_TEXTURE_2D, 0)
            gl.glActiveTexture(_GL_TEXTURE0 + 1)
            gl.glBindTexture(_GL_TEXTURE_2D, 0)
            gl.glActiveTexture(_GL_TEXTURE0)
            gl.glBindTexture(_GL_TEXTURE_2D, 0)
            self._composite_prog.release()
            self._vao.release()
            self._fbo_b.release()

            if matte_tex is not None:
                matte_tex.destroy()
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
        self._subj_fbo = None
        self._rim_fbo = None
        self._glow_fbo = None
        self._aux_fbo_a = None
        self._aux_fbo_b = None
        self._fx_fbo_a = None
        self._fx_fbo_b = None
        if self._vao is not None:
            if self._vao.isCreated():
                self._vao.destroy()
            self._vao = None
        for attr in (
            "_composite_prog",
            "_blit_prog",
            "_matte_place_prog",
            "_dilate_prog",
            "_blur_prog",
            "_color_grade_prog",
            "_rgb_split_prog",
            "_zoom_blur_prog",
            "_glitch_prog",
        ):
            prog = getattr(self, attr)
            if prog is not None:
                prog.removeAllShaders()
                setattr(self, attr, None)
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
