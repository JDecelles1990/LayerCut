"""Deterministic FFmpeg filter_complex compiler for multi-layer compositing and audio mix."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from layercut.core.media_probe import IMAGE_EXTENSIONS
from layercut.core.models import (
    BlendMode,
    CanvasCallout,
    Clip,
    Project,
    TrackKind,
    evaluate_callout_local_opacity,
    evaluate_callout_local_transform,
    evaluate_callout_state,
    evaluate_clip_opacity,
    evaluate_clip_transform,
    resolve_callout_attachment,
)
from layercut.paths import find_ffmpeg

# Single authoritative BlendMode -> FFmpeg blend filter mode mapping.
# None indicates normal Porter-Duff source-over compositing via overlay.
FFMPEG_BLEND_MODES: dict[BlendMode, str | None] = {
    BlendMode.NORMAL: None,
    BlendMode.MULTIPLY: "multiply",
    BlendMode.SCREEN: "screen",
    BlendMode.OVERLAY: "overlay",
    BlendMode.ADD: "addition",
    BlendMode.DARKEN: "darken",
    BlendMode.LIGHTEN: "lighten",
    BlendMode.DIFFERENCE: "difference",
}

SUPPORTED_VIDEO_ENCODERS = ("h264_nvenc", "libx264")


@dataclass(frozen=True)
class FilterGraphSpec:
    """Compiled FFmpeg inputs, filter_complex string, and output pad labels."""

    input_args: list[str]
    filter_complex: str
    video_out_label: str
    audio_out_label: str
    total_duration: float


def _is_image_source(path_str: str) -> bool:
    return Path(path_str).suffix.lower() in IMAGE_EXTENSIONS


def _clip_has_active_cutout(clip: Clip) -> bool:
    return bool(
        clip.cutout.enabled
        and clip.cutout.matte_path.strip()
        and (clip.cutout.remove_background or clip.cutout.outline_enabled)
    )


def _normalize_ffmpeg_hex_color(color_str: str, fallback: str = "#00f5ff") -> str:
    raw = str(color_str).strip()
    if raw.startswith("#"):
        raw = raw[1:]
    if len(raw) == 3 and all(ch in "0123456789abcdefABCDEF" for ch in raw):
        raw = "".join(ch * 2 for ch in raw)
    if len(raw) == 6 and all(ch in "0123456789abcdefABCDEF" for ch in raw):
        return f"#{raw.lower()}"
    return fallback


def _offset_expr(axis_expr: str, offset: float) -> str:
    if offset == 0.0:
        return axis_expr
    return f"{axis_expr}{offset:+g}"


def _fmt_expr_float(val: float) -> str:
    s = f"{float(val):.6f}".rstrip("0").rstrip(".")
    return s if s and s != "-0" else "0"


def _build_piecewise_linear_expr(
    points: Sequence[tuple[float, float]],
    *,
    time_var: str = "t",
) -> str:
    """Compile sorted (timeline_sec, value) points into a balanced-tree FFmpeg expression."""
    deduped: list[tuple[float, float]] = []
    for t_val, y_val in points:
        t_f = float(t_val)
        y_f = float(y_val)
        if deduped and abs(t_f - deduped[-1][0]) <= 1e-6:
            deduped[-1] = (t_f, y_f)
        else:
            deduped.append((t_f, y_f))

    if not deduped:
        return "0"
    if len(deduped) == 1:
        return f"{deduped[0][1]:.6f}"

    seg_exprs: list[str] = []
    for idx in range(len(deduped) - 1):
        t0, v0 = deduped[idx]
        t1, v1 = deduped[idx + 1]
        dt = t1 - t0
        if dt <= 1e-6 or abs(v1 - v0) < 1e-9:
            seg_exprs.append(_fmt_expr_float(v0))
        else:
            slope = (v1 - v0) / dt
            slope_s = _fmt_expr_float(slope)
            if slope_s == "0":
                seg_exprs.append(_fmt_expr_float(v0))
            else:
                sign = "" if slope_s.startswith("-") else "+"
                seg_exprs.append(
                    f"{_fmt_expr_float(v0)}{sign}{slope_s}*({time_var}-{_fmt_expr_float(t0)})"
                )

    def _build_tree(lo: int, hi: int) -> str:
        if lo == hi:
            return seg_exprs[lo]
        mid = (lo + hi) // 2
        t_split = _fmt_expr_float(deduped[mid + 1][0])
        return f"if(lte({time_var},{t_split}),{_build_tree(lo, mid)},{_build_tree(mid + 1, hi)})"

    core = _build_tree(0, len(seg_exprs) - 1)
    t_first = _fmt_expr_float(deduped[0][0])
    v_first = _fmt_expr_float(deduped[0][1])
    t_last = _fmt_expr_float(deduped[-1][0])
    v_last = _fmt_expr_float(deduped[-1][1])
    return f"if(lte({time_var},{t_first}),{v_first},if(gte({time_var},{t_last}),{v_last},{core}))"


@dataclass(frozen=True)
class _ClipMotionSpec:
    w_expr: str | None
    h_expr: str | None
    x_expr: str
    y_expr: str
    dynamic_scale: bool
    dynamic_overlay: bool
    static_opacity: float
    op_expr_T: str | None


def _resolve_clip_motion_exprs(
    clip: Clip,
    canvas_w: int,
    canvas_h: int,
) -> _ClipMotionSpec:
    """Return scale, overlay, and opacity expressions for static or keyframed clips."""
    if len(clip.keyframes) <= 1:
        # Safeguard 1: evaluate at clip.timeline_start so 0- and 1-keyframe clips match preview.
        static_tf = evaluate_clip_transform(clip, clip.timeline_start)
        static_opacity = evaluate_clip_opacity(clip, clip.timeline_start)
        return _ClipMotionSpec(
            w_expr=None,
            h_expr=None,
            x_expr=_offset_expr("(W-w)/2", static_tf.offset_x),
            y_expr=_offset_expr("(H-h)/2", static_tf.offset_y),
            dynamic_scale=False,
            dynamic_overlay=False,
            static_opacity=static_opacity,
            op_expr_T=None,
        )

    kfs = clip.keyframes
    scales = [kf.scale for kf in kfs]
    xs = [kf.offset_x for kf in kfs]
    ys = [kf.offset_y for kf in kfs]
    ops = [kf.opacity for kf in kfs]

    dynamic_scale = (max(scales) - min(scales)) >= 1e-6
    dynamic_x = (max(xs) - min(xs)) >= 1e-6
    dynamic_y = (max(ys) - min(ys)) >= 1e-6
    dynamic_opacity = (max(ops) - min(ops)) >= 1e-6

    w_expr: str | None = None
    h_expr: str | None = None
    if dynamic_scale:
        s_expr = _build_piecewise_linear_expr(
            [(clip.timeline_start + kf.time_offset, kf.scale) for kf in kfs],
            time_var="t",
        )
        w_expr = f"max(2,ceil({canvas_w}*({s_expr})-0.000001))"
        h_expr = f"max(2,ceil({canvas_h}*({s_expr})-0.000001))"

    if dynamic_x:
        ox_expr = _build_piecewise_linear_expr(
            [(clip.timeline_start + kf.time_offset, kf.offset_x) for kf in kfs],
            time_var="t",
        )
        x_expr = f"'((W-w)/2+({ox_expr}))'"
    else:
        x_expr = _offset_expr("(W-w)/2", xs[0])

    if dynamic_y:
        oy_expr = _build_piecewise_linear_expr(
            [(clip.timeline_start + kf.time_offset, kf.offset_y) for kf in kfs],
            time_var="t",
        )
        y_expr = f"'((H-h)/2+({oy_expr}))'"
    else:
        y_expr = _offset_expr("(H-h)/2", ys[0])

    op_expr_T = (
        _build_piecewise_linear_expr(
            [(clip.timeline_start + kf.time_offset, kf.opacity) for kf in kfs],
            time_var="T",
        )
        if dynamic_opacity
        else None
    )

    return _ClipMotionSpec(
        w_expr=w_expr,
        h_expr=h_expr,
        x_expr=x_expr,
        y_expr=y_expr,
        dynamic_scale=dynamic_scale,
        dynamic_overlay=dynamic_scale or dynamic_x or dynamic_y,
        static_opacity=ops[0],
        op_expr_T=op_expr_T,
    )


def _prepare_video_clip_chains(
    clip: Clip,
    input_index: int,
    canvas_w: int,
    canvas_h: int,
    fps: int,
    out_label: str,
    step_idx: int,
    *,
    is_image: bool,
    apply_opacity: bool,
    motion: _ClipMotionSpec,
) -> list[str]:
    """Build the trim, fps normalization, scale, and static/dynamic opacity filter chains."""
    trim_start = 0.0 if is_image else clip.source_in
    pts_expr = f"PTS-STARTPTS+{clip.timeline_start:.6f}/TB"
    static_tf = evaluate_clip_transform(clip, clip.timeline_start)
    target_w = max(2, math.ceil(canvas_w * static_tf.scale - 1e-6))
    target_h = max(2, math.ceil(canvas_h * static_tf.scale - 1e-6))

    if motion.dynamic_scale and motion.w_expr is not None and motion.h_expr is not None:
        scale_filter = (
            f"scale=w='{motion.w_expr}':h='{motion.h_expr}':force_original_aspect_ratio=decrease:eval=frame"
        )
    else:
        scale_filter = f"scale=w={target_w}:h={target_h}:force_original_aspect_ratio=decrease"

    if apply_opacity and motion.op_expr_T is not None:
        # Modulate alpha before dynamic scaling via a PTS-aligned 2x2 geq mask + scale2ref + multiply.
        chains = [
            f"[{input_index}:v]"
            f"trim=start={trim_start:.6f}:duration={clip.duration:.6f},"
            f"fps={fps},setpts={pts_expr},format=rgba,split=2[v_crgb_{step_idx}][v_ca0_{step_idx}]",
            f"color=c=black:s=2x2:r={fps}:d={clip.duration:.6f},"
            f"setpts={pts_expr},format=gray,"
            f"geq=lum='round(255*clip({motion.op_expr_T},0,1))'[v_op_s_{step_idx}]",
            f"[v_ca0_{step_idx}]alphaextract[v_caraw_{step_idx}]",
            f"[v_op_s_{step_idx}][v_caraw_{step_idx}]scale2ref=flags=neighbor[v_op_m_{step_idx}][v_caref_{step_idx}]",
            f"[v_caref_{step_idx}][v_op_m_{step_idx}]blend=all_mode=multiply[v_camod_{step_idx}]",
            f"[v_crgb_{step_idx}][v_camod_{step_idx}]alphamerge,{scale_filter},format=rgba[{out_label}]",
        ]
        return chains

    parts = [
        f"[{input_index}:v]"
        f"trim=start={trim_start:.6f}:duration={clip.duration:.6f}",
        f"fps={fps}",
        f"setpts={pts_expr}",
    ]
    if motion.dynamic_scale:
        # Convert to rgba BEFORE scale=eval=frame so odd dynamic dimensions never fail yuv420p chroma rules.
        parts.append("format=rgba")
        if apply_opacity and motion.static_opacity < 1.0:
            parts.append(f"colorchannelmixer=aa={motion.static_opacity:.6f}")
        parts.append(scale_filter)
        parts.append("format=rgba")
    else:
        parts.append(scale_filter)
        parts.append("format=rgba")
        if apply_opacity and motion.static_opacity < 1.0:
            parts.append(f"colorchannelmixer=aa={motion.static_opacity:.6f}")

    return [f"{','.join(parts)}[{out_label}]"]


def _append_scaled_layer_chains(
    source_label: str,
    clip: Clip,
    canvas_w: int,
    canvas_h: int,
    fps: int,
    out_label: str,
    step_idx: int,
    *,
    apply_opacity: bool,
    motion: _ClipMotionSpec,
) -> list[str]:
    """Scale an already-trimmed/alphamerged RGBA source stream and apply static/dynamic opacity."""
    pts_expr = f"PTS-STARTPTS+{clip.timeline_start:.6f}/TB"
    static_tf = evaluate_clip_transform(clip, clip.timeline_start)
    target_w = max(2, math.ceil(canvas_w * static_tf.scale - 1e-6))
    target_h = max(2, math.ceil(canvas_h * static_tf.scale - 1e-6))

    if motion.dynamic_scale and motion.w_expr is not None and motion.h_expr is not None:
        scale_filter = (
            f"scale=w='{motion.w_expr}':h='{motion.h_expr}':force_original_aspect_ratio=decrease:eval=frame"
        )
    else:
        scale_filter = f"scale=w={target_w}:h={target_h}:force_original_aspect_ratio=decrease"

    if apply_opacity and motion.op_expr_T is not None:
        return [
            f"[{source_label}]format=rgba,split=2[v_crgb_{step_idx}][v_ca0_{step_idx}]",
            f"color=c=black:s=2x2:r={fps}:d={clip.duration:.6f},"
            f"setpts={pts_expr},format=gray,"
            f"geq=lum='round(255*clip({motion.op_expr_T},0,1))'[v_op_s_{step_idx}]",
            f"[v_ca0_{step_idx}]alphaextract[v_caraw_{step_idx}]",
            f"[v_op_s_{step_idx}][v_caraw_{step_idx}]scale2ref=flags=neighbor[v_op_m_{step_idx}][v_caref_{step_idx}]",
            f"[v_caref_{step_idx}][v_op_m_{step_idx}]blend=all_mode=multiply[v_camod_{step_idx}]",
            f"[v_crgb_{step_idx}][v_camod_{step_idx}]alphamerge,{scale_filter},format=rgba[{out_label}]",
        ]

    parts = [f"[{source_label}]format=rgba"]
    if apply_opacity and motion.static_opacity < 1.0:
        parts.append(f"colorchannelmixer=aa={motion.static_opacity:.6f}")
    parts.append(scale_filter)
    parts.append("format=rgba")
    return [f"{','.join(parts)}[{out_label}]"]


def _prepare_cutout_video_clip_chains(
    clip: Clip,
    input_index: int,
    matte_index: int,
    canvas_w: int,
    canvas_h: int,
    fps: int,
    out_label: str,
    step_idx: int,
    *,
    is_image: bool,
    matte_is_looped: bool,
    apply_opacity: bool,
    motion: _ClipMotionSpec,
) -> tuple[list[str], bool]:
    """Build cutout + optional neon-outline/glow chains; returns (chains, is_full_canvas)."""
    trim_start = 0.0 if is_image else clip.source_in
    matte_trim_start = 0.0 if matte_is_looped else clip.source_in
    pts_expr = f"PTS-STARTPTS+{clip.timeline_start:.6f}/TB"
    lo = float(clip.cutout.matte_threshold) - 0.1

    chains: list[str] = [
        f"[{input_index}:v]"
        f"trim=start={trim_start:.6f}:duration={clip.duration:.6f},"
        f"fps={fps},setpts={pts_expr},format=rgb24[v_c_fg0_{step_idx}]",
        f"[{matte_index}:v]"
        f"trim=start={matte_trim_start:.6f}:duration={clip.duration:.6f},"
        f"fps={fps},setpts={pts_expr},format=gray[v_c_mt0_{step_idx}]",
        f"[v_c_mt0_{step_idx}][v_c_fg0_{step_idx}]scale2ref=flags=bilinear[v_c_mtref_{step_idx}][v_c_fgref_{step_idx}]",
        f"[v_c_mtref_{step_idx}]format=gray,lut=y='clip((val/255.0-{lo:.6f})/0.2,0,1)*255'[v_c_mth_{step_idx}]",
    ]

    if not clip.cutout.outline_enabled:
        chains.append(
            f"[v_c_fgref_{step_idx}][v_c_mth_{step_idx}]alphamerge,format=rgba[v_c_cut_{step_idx}]"
        )
        chains.extend(
            _append_scaled_layer_chains(
                f"v_c_cut_{step_idx}",
                clip,
                canvas_w,
                canvas_h,
                fps,
                out_label,
                step_idx,
                apply_opacity=apply_opacity,
                motion=motion,
            )
        )
        return chains, False

    static_tf = evaluate_clip_transform(clip, clip.timeline_start)
    target_w = max(2, math.ceil(canvas_w * static_tf.scale - 1e-6))
    target_h = max(2, math.ceil(canvas_h * static_tf.scale - 1e-6))
    if motion.dynamic_scale and motion.w_expr is not None and motion.h_expr is not None:
        scale_filter = (
            f"scale=w='{motion.w_expr}':h='{motion.h_expr}':force_original_aspect_ratio=decrease:eval=frame"
        )
    else:
        scale_filter = f"scale=w={target_w}:h={target_h}:force_original_aspect_ratio=decrease"
    eval_suffix = ":eval=frame" if motion.dynamic_overlay else ""

    if clip.cutout.remove_background:
        chains.append(
            f"[v_c_fgref_{step_idx}][v_c_mth_{step_idx}]alphamerge,format=rgba,"
            f"{scale_filter},format=rgba[v_c_subjs_{step_idx}]"
        )
    else:
        chains.append(f"[v_c_fgref_{step_idx}]split=2[v_c_fga_{step_idx}][v_c_fgb_{step_idx}]")
        chains.append(
            f"[v_c_fga_{step_idx}][v_c_mth_{step_idx}]alphamerge,format=rgba,"
            f"{scale_filter},format=rgba[v_c_subjs_{step_idx}]"
        )
        chains.append(
            f"[v_c_fgb_{step_idx}]format=rgba,{scale_filter},format=rgba[v_c_bgs_{step_idx}]"
        )
        chains.append(
            f"color=c=black@0.0:s={canvas_w}x{canvas_h}:r={fps}:d={clip.duration:.6f},"
            f"setpts={pts_expr},format=rgba[v_c_bgblank_{step_idx}]"
        )
        chains.append(
            f"[v_c_bgblank_{step_idx}][v_c_bgs_{step_idx}]"
            f"overlay=x={motion.x_expr}:y={motion.y_expr}{eval_suffix}:format=rgb,format=rgba[v_c_bgcanv_{step_idx}]"
        )

    chains.append(
        f"color=c=black@0.0:s={canvas_w}x{canvas_h}:r={fps}:d={clip.duration:.6f},"
        f"setpts={pts_expr},format=rgba[v_c_sblank_{step_idx}]"
    )
    chains.append(
        f"[v_c_sblank_{step_idx}][v_c_subjs_{step_idx}]"
        f"overlay=x={motion.x_expr}:y={motion.y_expr}{eval_suffix}:format=rgb,format=rgba,"
        f"split=2[v_c_skeep_{step_idx}][v_c_sa_{step_idx}]"
    )
    chains.append(f"[v_c_sa_{step_idx}]alphaextract[v_c_csubj_{step_idx}]")

    dil_steps = max(1, int(clip.cutout.outline_thickness))
    dil_chain = ",".join(
        "dilation=coordinates=90" if (i % 3) == 1 else "dilation=coordinates=255"
        for i in range(dil_steps)
    )
    op_out = float(clip.cutout.outline_opacity)
    if clip.cutout.outline_glow > 0:
        g_sigma = float(clip.cutout.outline_glow) * 0.5
        chains.append(
            f"[v_c_csubj_{step_idx}]{dil_chain},gblur=sigma=0.85:steps=2,split=2[v_c_rim_{step_idx}][v_c_g0_{step_idx}]"
        )
        chains.append(
            f"[v_c_g0_{step_idx}]gblur=sigma={g_sigma:.4f}:steps=2[v_c_glow_{step_idx}]"
        )
        chains.append(
            f"[v_c_rim_{step_idx}][v_c_glow_{step_idx}]"
            f"lut2=c0='min(255,round((x+y*0.85*(255-x)/255.0)*{op_out:.6f}))'[v_c_oa_{step_idx}]"
        )
    else:
        chains.append(
            f"[v_c_csubj_{step_idx}]{dil_chain},gblur=sigma=0.85:steps=2,"
            f"lut=y='min(255,round(val*{op_out:.6f}))'[v_c_oa_{step_idx}]"
        )

    hex_col = _normalize_ffmpeg_hex_color(clip.cutout.outline_color)
    chains.append(
        f"color=c={hex_col}:s={canvas_w}x{canvas_h}:r={fps}:d={clip.duration:.6f},"
        f"setpts={pts_expr},format=rgba[v_c_ocol_{step_idx}]"
    )
    chains.append(f"[v_c_ocol_{step_idx}][v_c_oa_{step_idx}]alphamerge[v_c_outl_{step_idx}]")

    pre_op_label = f"v_c_comp0_{step_idx}" if (apply_opacity and (motion.op_expr_T is not None or motion.static_opacity < 1.0)) else out_label
    if clip.cutout.remove_background:
        chains.append(
            f"[v_c_outl_{step_idx}][v_c_skeep_{step_idx}]overlay=format=rgb,format=rgba[{pre_op_label}]"
        )
    else:
        chains.append(
            f"[v_c_bgcanv_{step_idx}][v_c_outl_{step_idx}]overlay=format=rgb,format=rgba[v_c_bgout_{step_idx}]"
        )
        chains.append(
            f"[v_c_bgout_{step_idx}][v_c_skeep_{step_idx}]overlay=format=rgb,format=rgba[{pre_op_label}]"
        )

    if apply_opacity and motion.op_expr_T is not None:
        chains.append(f"[{pre_op_label}]split=2[v_c_oprgb_{step_idx}][v_c_opa0_{step_idx}]")
        chains.append(
            f"color=c=black:s=2x2:r={fps}:d={clip.duration:.6f},"
            f"setpts={pts_expr},format=gray,"
            f"geq=lum='round(255*clip({motion.op_expr_T},0,1))',"
            f"scale=w={canvas_w}:h={canvas_h}:flags=neighbor[v_c_opm_{step_idx}]"
        )
        chains.append(f"[v_c_opa0_{step_idx}]alphaextract[v_c_oparaw_{step_idx}]")
        chains.append(
            f"[v_c_oparaw_{step_idx}][v_c_opm_{step_idx}]blend=all_mode=multiply[v_c_opmod_{step_idx}]"
        )
        chains.append(
            f"[v_c_oprgb_{step_idx}][v_c_opmod_{step_idx}]alphamerge,format=rgba[{out_label}]"
        )
    elif apply_opacity and motion.static_opacity < 1.0:
        chains.append(
            f"[{pre_op_label}]colorchannelmixer=aa={motion.static_opacity:.6f}[{out_label}]"
        )

    return chains, True


@dataclass(frozen=True)
class _CalloutMotionSpec:
    w_expr: str | None
    h_expr: str | None
    x_expr: str
    y_expr: str
    dynamic_scale: bool
    dynamic_overlay: bool
    static_scale: float
    static_opacity: float
    op_expr_T: str | None


def _resolve_callout_motion_exprs(
    callout: CanvasCallout,
    project: Project,
) -> _CalloutMotionSpec:
    """Return scale, overlay, and opacity expressions for static, keyframed, or attached callouts."""
    resolved = resolve_callout_attachment(callout, project)
    clip_has_motion = resolved is not None and len(resolved[1].keyframes) > 1
    callout_has_motion = len(callout.keyframes) > 1

    if not clip_has_motion and not callout_has_motion:
        st = evaluate_callout_state(callout, project, callout.timeline_start)
        assert st is not None
        return _CalloutMotionSpec(
            w_expr=None,
            h_expr=None,
            x_expr=_offset_expr("(W-w)/2", st.offset_x),
            y_expr=_offset_expr("(H-h)/2", st.offset_y),
            dynamic_scale=False,
            dynamic_overlay=False,
            static_scale=st.scale,
            static_opacity=st.opacity,
            op_expr_T=None,
        )

    knot_times: list[float] = []
    if callout_has_motion:
        knot_times.extend(callout.timeline_start + kf.time_offset for kf in callout.keyframes)
    if clip_has_motion and resolved is not None:
        clip = resolved[1]
        knot_times.extend(clip.timeline_start + kf.time_offset for kf in clip.keyframes)
    knot_times.sort()

    dedup_times: list[float] = []
    for kt in knot_times:
        if dedup_times and abs(kt - dedup_times[-1]) <= 1e-6:
            continue
        dedup_times.append(kt)

    scales: list[float] = []
    xs: list[float] = []
    ys: list[float] = []
    ops: list[float] = []
    for kt in dedup_times:
        local_tf = evaluate_callout_local_transform(callout, kt)
        local_op = evaluate_callout_local_opacity(callout, kt)
        if resolved is not None:
            _track, clip = resolved
            clip_tf = evaluate_clip_transform(clip, kt)
            clip_op = evaluate_clip_opacity(clip, kt)
            scales.append(max(1e-4, local_tf.scale * clip_tf.scale))
            xs.append(clip_tf.offset_x + local_tf.offset_x * clip_tf.scale)
            ys.append(clip_tf.offset_y + local_tf.offset_y * clip_tf.scale)
            ops.append(min(1.0, max(0.0, local_op * clip_op)))
        else:
            scales.append(max(1e-4, local_tf.scale))
            xs.append(local_tf.offset_x)
            ys.append(local_tf.offset_y)
            ops.append(min(1.0, max(0.0, local_op)))

    dynamic_scale = (max(scales) - min(scales)) >= 1e-6
    dynamic_x = (max(xs) - min(xs)) >= 1e-6
    dynamic_y = (max(ys) - min(ys)) >= 1e-6
    dynamic_opacity = (max(ops) - min(ops)) >= 1e-6

    w_expr: str | None = None
    h_expr: str | None = None
    if dynamic_scale:
        s_expr = _build_piecewise_linear_expr(
            list(zip(dedup_times, scales)),
            time_var="t",
        )
        w_expr = f"max(2,round(iw*({s_expr})))"
        h_expr = f"max(2,round(ih*({s_expr})))"

    if dynamic_x:
        ox_expr = _build_piecewise_linear_expr(
            list(zip(dedup_times, xs)),
            time_var="t",
        )
        x_expr = f"'((W-w)/2+({ox_expr}))'"
    else:
        x_expr = _offset_expr("(W-w)/2", xs[0])

    if dynamic_y:
        oy_expr = _build_piecewise_linear_expr(
            list(zip(dedup_times, ys)),
            time_var="t",
        )
        y_expr = f"'((H-h)/2+({oy_expr}))'"
    else:
        y_expr = _offset_expr("(H-h)/2", ys[0])

    op_expr_T = (
        _build_piecewise_linear_expr(
            list(zip(dedup_times, ops)),
            time_var="T",
        )
        if dynamic_opacity
        else None
    )

    return _CalloutMotionSpec(
        w_expr=w_expr,
        h_expr=h_expr,
        x_expr=x_expr,
        y_expr=y_expr,
        dynamic_scale=dynamic_scale,
        dynamic_overlay=dynamic_scale or dynamic_x or dynamic_y,
        static_scale=scales[0],
        static_opacity=ops[0],
        op_expr_T=op_expr_T,
    )


def _prepare_callout_chains(
    callout: CanvasCallout,
    input_index: int,
    fps: int,
    out_label: str,
    step_idx: int,
    *,
    apply_opacity: bool,
    motion: _CalloutMotionSpec,
) -> list[str]:
    """Build PTS-aligned trim, optional native-pixel scaling, and static/dynamic opacity chains."""
    pts_expr = f"PTS-STARTPTS+{callout.timeline_start:.6f}/TB"
    scale_filter: str | None = None
    if motion.dynamic_scale and motion.w_expr is not None and motion.h_expr is not None:
        scale_filter = f"scale=w='{motion.w_expr}':h='{motion.h_expr}':flags=bilinear:eval=frame"
    elif abs(motion.static_scale - 1.0) >= 1e-6:
        scale_filter = (
            f"scale=w='max(2,round(iw*{motion.static_scale:.6f}))':"
            f"h='max(2,round(ih*{motion.static_scale:.6f}))':flags=bilinear"
        )

    if apply_opacity and motion.op_expr_T is not None:
        tail_filters = f"{scale_filter},format=rgba" if scale_filter is not None else "format=rgba"
        return [
            f"[{input_index}:v]"
            f"trim=start=0.000000:duration={callout.duration:.6f},"
            f"fps={fps},setpts={pts_expr},format=rgba,split=2[v_crgb_{step_idx}][v_ca0_{step_idx}]",
            f"color=c=black:s=2x2:r={fps}:d={callout.duration:.6f},"
            f"setpts={pts_expr},format=gray,"
            f"geq=lum='round(255*clip({motion.op_expr_T},0,1))'[v_op_s_{step_idx}]",
            f"[v_ca0_{step_idx}]alphaextract[v_caraw_{step_idx}]",
            f"[v_op_s_{step_idx}][v_caraw_{step_idx}]scale2ref=flags=neighbor[v_op_m_{step_idx}][v_caref_{step_idx}]",
            f"[v_caref_{step_idx}][v_op_m_{step_idx}]blend=all_mode=multiply[v_camod_{step_idx}]",
            f"[v_crgb_{step_idx}][v_camod_{step_idx}]alphamerge,{tail_filters}[{out_label}]",
        ]

    parts = [
        f"[{input_index}:v]"
        f"trim=start=0.000000:duration={callout.duration:.6f}",
        f"fps={fps}",
        f"setpts={pts_expr}",
        "format=rgba",
    ]
    if apply_opacity and motion.static_opacity < 1.0:
        parts.append(f"colorchannelmixer=aa={motion.static_opacity:.6f}")
    if scale_filter is not None:
        parts.append(scale_filter)
        parts.append("format=rgba")

    return [f"{','.join(parts)}[{out_label}]"]


def build_filter_complex(
    project: Project,
    *,
    callout_images: Mapping[str, Path | str] | None = None,
) -> FilterGraphSpec:
    """Compile a Project into a deterministic RGB filter_complex graph and 48kHz audio mix."""
    total_duration = project.duration
    if total_duration <= 0.0:
        raise ValueError("Cannot build export filter_complex for an empty or zero-duration project")

    canvas_w, canvas_h = project.resolution.dimensions
    fps = project.fps

    input_args: list[str] = []
    chains: list[str] = []
    next_input_idx = 0

    def register_image_input(path_str: str, duration: float) -> int:
        nonlocal next_input_idx
        idx = next_input_idx
        next_input_idx += 1
        input_args.extend(
            [
                "-loop",
                "1",
                "-framerate",
                str(fps),
                "-t",
                f"{duration:.6f}",
                "-i",
                path_str,
            ]
        )
        return idx

    def register_input(clip: Clip, *, is_image: bool) -> int:
        if is_image:
            return register_image_input(clip.source_path, clip.duration)
        nonlocal next_input_idx
        idx = next_input_idx
        next_input_idx += 1
        input_args.extend(["-i", clip.source_path])
        return idx

    def register_matte_input(matte_path: str, duration: float, *, clip_is_image: bool) -> tuple[int, bool]:
        if _is_image_source(matte_path):
            return register_image_input(matte_path, duration), True
        nonlocal next_input_idx
        idx = next_input_idx
        next_input_idx += 1
        if clip_is_image:
            input_args.extend(["-stream_loop", "-1", "-t", f"{duration:.6f}", "-i", matte_path])
            return idx, True
        input_args.extend(["-i", matte_path])
        return idx, False

    def append_blended_overlay(
        base_in: str,
        base_out: str,
        layer_label: str,
        step_idx: int,
        *,
        ff_mode: str,
        x_expr: str,
        y_expr: str,
        eval_suffix: str,
        enable_expr: str,
        static_opacity: float,
        op_expr_T: str | None,
    ) -> None:
        chains.append(
            f"color=c=black@0.0:s={canvas_w}x{canvas_h}:r={fps}:d={total_duration:.6f},"
            f"format=rgba[v_lbg_{step_idx}]"
        )
        chains.append(
            f"[v_lbg_{step_idx}][{layer_label}]"
            f"overlay=x={x_expr}:y={y_expr}{eval_suffix}:format=rgb:eof_action=pass:enable='{enable_expr}',"
            f"format=rgba,split=2[v_lrgb_{step_idx}][v_la_src_{step_idx}]"
        )
        chains.append(f"[{base_in}]split=2[v_bblend_src_{step_idx}][v_bkeep_{step_idx}]")
        chains.append(f"[v_bblend_src_{step_idx}]format=gbrp[v_bblend_{step_idx}]")
        chains.append(f"[v_lrgb_{step_idx}]format=gbrp[v_tblend_{step_idx}]")
        chains.append(
            f"[v_bblend_{step_idx}][v_tblend_{step_idx}]blend=all_mode={ff_mode},format=rgba[v_blended_rgb_{step_idx}]"
        )
        chains.append(f"[v_la_src_{step_idx}]alphaextract[v_la_{step_idx}]")
        if op_expr_T is not None:
            chains.append(
                f"color=c=black:s=2x2:r={fps}:d={total_duration:.6f},"
                f"setpts=PTS-STARTPTS,format=gray,"
                f"geq=lum='round(255*clip({op_expr_T},0,1))',"
                f"scale=w={canvas_w}:h={canvas_h}:flags=neighbor[v_op_mask_{step_idx}]"
            )
            chains.append(f"[v_la_{step_idx}][v_op_mask_{step_idx}]blend=all_mode=multiply[v_la_mod_{step_idx}]")
            chains.append(
                f"[v_blended_rgb_{step_idx}][v_la_mod_{step_idx}]alphamerge[v_blended_rgba_{step_idx}]"
            )
        else:
            opacity_suffix = (
                f",colorchannelmixer=aa={static_opacity:.6f}"
                if static_opacity < 1.0
                else ""
            )
            chains.append(
                f"[v_blended_rgb_{step_idx}][v_la_{step_idx}]alphamerge{opacity_suffix}[v_blended_rgba_{step_idx}]"
            )
        chains.append(
            f"[v_bkeep_{step_idx}][v_blended_rgba_{step_idx}]overlay=format=rgb,format=rgba[{base_out}]"
        )

    # Base opaque black canvas spanning [0, total_duration].
    chains.append(
        f"color=c=black:s={canvas_w}x{canvas_h}:r={fps}:d={total_duration:.6f},format=rgba[v_base_0]"
    )

    video_step = 0
    audio_sources: list[tuple[int, Clip]] = []

    # Composite visible video tracks bottom-to-top (V1 -> V4).
    for track in project.tracks:
        if track.kind is not TrackKind.VIDEO:
            continue
        sorted_clips = sorted(track.clips, key=lambda c: (c.timeline_start, c.id))
        for clip in sorted_clips:
            is_image = _is_image_source(clip.source_path)
            needs_video = track.visible
            needs_audio = (not track.muted) and (not clip.muted) and clip.has_audio and (not is_image)

            if not needs_video and not needs_audio:
                continue

            in_idx = register_input(clip, is_image=is_image)
            if needs_audio:
                audio_sources.append((in_idx, clip))

            if not needs_video:
                continue

            k = video_step
            video_step += 1
            base_in = f"v_base_{k}"
            base_out = f"v_base_{k + 1}"
            clip_label = f"v_clip_{k}"

            motion = _resolve_clip_motion_exprs(clip, canvas_w, canvas_h)
            eval_suffix = ":eval=frame" if motion.dynamic_overlay else ""
            enable_expr = f"gte(t,{clip.timeline_start:.6f})*lt(t,{clip.timeline_end:.6f})"

            ff_mode = FFMPEG_BLEND_MODES[clip.blend_mode]
            has_cutout = _clip_has_active_cutout(clip)
            if has_cutout:
                matte_idx, matte_looped = register_matte_input(
                    clip.cutout.matte_path,
                    clip.duration,
                    clip_is_image=is_image,
                )
                cut_chains, is_full_canvas = _prepare_cutout_video_clip_chains(
                    clip,
                    in_idx,
                    matte_idx,
                    canvas_w,
                    canvas_h,
                    fps,
                    clip_label,
                    k,
                    is_image=is_image,
                    matte_is_looped=matte_looped,
                    apply_opacity=(ff_mode is None),
                    motion=motion,
                )
                chains.extend(cut_chains)
                ov_x = "0" if is_full_canvas else motion.x_expr
                ov_y = "0" if is_full_canvas else motion.y_expr
                ov_eval = "" if is_full_canvas else eval_suffix
                if ff_mode is None:
                    chains.append(
                        f"[{base_in}][{clip_label}]"
                        f"overlay=x={ov_x}:y={ov_y}{ov_eval}:format=rgb:eof_action=pass:enable='{enable_expr}',"
                        f"format=rgba[{base_out}]"
                    )
                else:
                    append_blended_overlay(
                        base_in,
                        base_out,
                        clip_label,
                        k,
                        ff_mode=ff_mode,
                        x_expr=ov_x,
                        y_expr=ov_y,
                        eval_suffix=ov_eval,
                        enable_expr=enable_expr,
                        static_opacity=motion.static_opacity,
                        op_expr_T=motion.op_expr_T,
                    )
            elif ff_mode is None:
                chains.extend(
                    _prepare_video_clip_chains(
                        clip,
                        in_idx,
                        canvas_w,
                        canvas_h,
                        fps,
                        clip_label,
                        k,
                        is_image=is_image,
                        apply_opacity=True,
                        motion=motion,
                    )
                )
                chains.append(
                    f"[{base_in}][{clip_label}]"
                    f"overlay=x={motion.x_expr}:y={motion.y_expr}{eval_suffix}:format=rgb:eof_action=pass:enable='{enable_expr}',"
                    f"format=rgba[{base_out}]"
                )
            else:
                # Place full-alpha clip onto a full-duration transparent canvas so timestamps and
                # outside-bounds pixels are transparent, blend in planar RGB (gbrp) with base as
                # input 0 (A) and top as input 1 (B) for GLSL overlay parity, then re-attach alpha.
                chains.extend(
                    _prepare_video_clip_chains(
                        clip,
                        in_idx,
                        canvas_w,
                        canvas_h,
                        fps,
                        clip_label,
                        k,
                        is_image=is_image,
                        apply_opacity=False,
                        motion=motion,
                    )
                )
                append_blended_overlay(
                    base_in,
                    base_out,
                    clip_label,
                    k,
                    ff_mode=ff_mode,
                    x_expr=motion.x_expr,
                    y_expr=motion.y_expr,
                    eval_suffix=eval_suffix,
                    enable_expr=enable_expr,
                    static_opacity=motion.static_opacity,
                    op_expr_T=motion.op_expr_T,
                )

    # Composite active CanvasCallout pins on top of V1-V4 in project.callouts order.
    if callout_images:
        for callout in project.callouts:
            png_path = callout_images.get(callout.id)
            if png_path is None:
                continue
            c_idx = register_image_input(str(png_path), callout.duration)
            k = video_step
            video_step += 1
            base_in = f"v_base_{k}"
            base_out = f"v_base_{k + 1}"
            callout_label = f"v_callout_{k}"

            motion = _resolve_callout_motion_exprs(callout, project)
            eval_suffix = ":eval=frame" if motion.dynamic_overlay else ""
            enable_expr = f"gte(t,{callout.timeline_start:.6f})*lt(t,{callout.timeline_end:.6f})"

            ff_mode = FFMPEG_BLEND_MODES[callout.blend_mode]
            if ff_mode is None:
                chains.extend(
                    _prepare_callout_chains(
                        callout,
                        c_idx,
                        fps,
                        callout_label,
                        k,
                        apply_opacity=True,
                        motion=motion,
                    )
                )
                chains.append(
                    f"[{base_in}][{callout_label}]"
                    f"overlay=x={motion.x_expr}:y={motion.y_expr}{eval_suffix}:format=rgb:eof_action=pass:enable='{enable_expr}',"
                    f"format=rgba[{base_out}]"
                )
            else:
                chains.extend(
                    _prepare_callout_chains(
                        callout,
                        c_idx,
                        fps,
                        callout_label,
                        k,
                        apply_opacity=False,
                        motion=motion,
                    )
                )
                append_blended_overlay(
                    base_in,
                    base_out,
                    callout_label,
                    k,
                    ff_mode=ff_mode,
                    x_expr=motion.x_expr,
                    y_expr=motion.y_expr,
                    eval_suffix=eval_suffix,
                    enable_expr=enable_expr,
                    static_opacity=motion.static_opacity,
                    op_expr_T=motion.op_expr_T,
                )

    chains.append(f"[v_base_{video_step}]format=yuv420p[vout]")

    # Collect dedicated audio track clips (A1-A2).
    for track in project.tracks:
        if track.kind is not TrackKind.AUDIO or track.muted:
            continue
        sorted_clips = sorted(track.clips, key=lambda c: (c.timeline_start, c.id))
        for clip in sorted_clips:
            if clip.muted:
                continue
            in_idx = register_input(clip, is_image=False)
            audio_sources.append((in_idx, clip))

    # Silent 48kHz stereo bed guarantees deterministic duration and clean silence in gaps.
    chains.append(
        f"anullsrc=channel_layout=stereo:sample_rate=48000,"
        f"atrim=0:{total_duration:.6f},asetpts=PTS-STARTPTS[a_base]"
    )

    if not audio_sources:
        chains.append("[a_base]anull[aout]")
    else:
        mix_inputs = ["[a_base]"]
        for m, (in_idx, clip) in enumerate(audio_sources):
            label = f"a_clip_{m}"
            vol_filter = f",volume={clip.volume:.6f}" if clip.volume != 1.0 else ""
            delay_ms = round(clip.timeline_start * 1000.0)
            delay_filter = f",adelay={delay_ms}:all=1" if delay_ms > 0 else ""
            chains.append(
                f"[{in_idx}:a]"
                f"atrim=start={clip.source_in:.6f}:duration={clip.duration:.6f},"
                f"asetpts=PTS-STARTPTS,"
                f"aresample=48000,"
                f"aformat=sample_fmts=fltp:channel_layouts=stereo"
                f"{vol_filter}{delay_filter}[{label}]"
            )
            mix_inputs.append(f"[{label}]")

        chains.append(
            f"{''.join(mix_inputs)}"
            f"amix=inputs={len(mix_inputs)}:duration=first:normalize=0:dropout_transition=0[aout]"
        )

    return FilterGraphSpec(
        input_args=input_args,
        filter_complex=";".join(chains),
        video_out_label="[vout]",
        audio_out_label="[aout]",
        total_duration=total_duration,
    )


def build_export_command(
    project: Project,
    output_path: str | Path,
    *,
    video_encoder: str = "libx264",
    ffmpeg_bin: str | Path | None = None,
    callout_images: Mapping[str, Path | str] | None = None,
) -> list[str]:
    """Assemble the full FFmpeg CLI argument vector for exporting a Project to MP4."""
    if video_encoder not in SUPPORTED_VIDEO_ENCODERS:
        raise ValueError(
            f"Unsupported video_encoder {video_encoder!r}; expected one of {SUPPORTED_VIDEO_ENCODERS}"
        )

    ffmpeg_exe = Path(ffmpeg_bin) if ffmpeg_bin is not None else find_ffmpeg()
    spec = build_filter_complex(project, callout_images=callout_images)

    if video_encoder == "h264_nvenc":
        encoder_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p"]
    else:
        encoder_args = ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]

    return [
        str(ffmpeg_exe),
        "-hide_banner",
        "-y",
        *spec.input_args,
        "-filter_complex",
        spec.filter_complex,
        "-map",
        spec.video_out_label,
        "-map",
        spec.audio_out_label,
        *encoder_args,
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-progress",
        "pipe:1",
        "-nostats",
        str(output_path),
    ]
