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
    SmoothSlowMoMode,
    TrackKind,
    callout_has_animated_text_color,
    clip_source_span,
    evaluate_callout_local_opacity,
    evaluate_callout_local_transform,
    evaluate_callout_state,
    evaluate_clip_opacity,
    evaluate_clip_transform,
    parse_hex_rgb,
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
    static_rotation_deg: float = 0.0
    rot_rad_expr_t: str | None = None
    scale_expr_t: str | None = None
    s_ref: float = 1.0


def _resolve_clip_motion_exprs(
    clip: Clip,
    canvas_w: int,
    canvas_h: int,
) -> _ClipMotionSpec:
    """Return scale, rotate, overlay, and opacity expressions for static or keyframed clips."""
    if len(clip.keyframes) <= 1:
        # Safeguard 1: evaluate at clip.timeline_start so 0- and 1-keyframe clips match preview.
        static_tf = evaluate_clip_transform(clip, clip.timeline_start)
        static_opacity = evaluate_clip_opacity(clip, clip.timeline_start)
        rot_deg = float(static_tf.rotation_deg)
        rot_rad_expr_t = f"{math.radians(rot_deg):.8f}" if abs(rot_deg) >= 1e-6 else None
        return _ClipMotionSpec(
            w_expr=None,
            h_expr=None,
            x_expr=_offset_expr("(W-w)/2", static_tf.offset_x),
            y_expr=_offset_expr("(H-h)/2", static_tf.offset_y),
            dynamic_scale=False,
            dynamic_overlay=False,
            static_opacity=static_opacity,
            op_expr_T=None,
            static_rotation_deg=rot_deg,
            rot_rad_expr_t=rot_rad_expr_t,
            scale_expr_t=None,
            s_ref=max(0.05, float(static_tf.scale)),
        )

    kfs = clip.keyframes
    scales = [kf.scale for kf in kfs]
    xs = [kf.offset_x for kf in kfs]
    ys = [kf.offset_y for kf in kfs]
    ops = [kf.opacity for kf in kfs]
    rots = [kf.rotation_deg for kf in kfs]

    dynamic_scale = (max(scales) - min(scales)) >= 1e-6
    dynamic_x = (max(xs) - min(xs)) >= 1e-6
    dynamic_y = (max(ys) - min(ys)) >= 1e-6
    dynamic_opacity = (max(ops) - min(ops)) >= 1e-6
    dynamic_rot = (max(rots) - min(rots)) >= 1e-6

    rot_rad_expr_t: str | None
    if dynamic_rot:
        rot_rad_expr_t = _build_piecewise_linear_expr(
            [(clip.timeline_start + kf.time_offset, math.radians(kf.rotation_deg)) for kf in kfs],
            time_var="t",
        )
    elif abs(rots[0]) >= 1e-6:
        rot_rad_expr_t = f"{math.radians(rots[0]):.8f}"
    else:
        rot_rad_expr_t = None

    w_expr: str | None = None
    h_expr: str | None = None
    scale_expr_t: str | None = None
    s_ref = max(0.05, min(max(scales), 2.0))
    if dynamic_scale:
        scale_expr_t = _build_piecewise_linear_expr(
            [(clip.timeline_start + kf.time_offset, kf.scale) for kf in kfs],
            time_var="t",
        )
        w_expr = f"max(2,ceil({canvas_w}*({scale_expr_t})-0.000001))"
        h_expr = f"max(2,ceil({canvas_h}*({scale_expr_t})-0.000001))"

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
        dynamic_overlay=dynamic_scale or dynamic_x or dynamic_y or (rot_rad_expr_t is not None),
        static_opacity=ops[0],
        op_expr_T=op_expr_T,
        static_rotation_deg=float(rots[0]),
        rot_rad_expr_t=rot_rad_expr_t,
        scale_expr_t=scale_expr_t,
        s_ref=s_ref,
    )


def _resolve_fx_stream_width(
    clip: Clip,
    canvas_w: int,
    canvas_h: int,
    *,
    dynamic_scale: bool,
    clip_source_dims: Mapping[str, tuple[int, int]] | None = None,
) -> int:
    """Resolve the exact pixel width of the clip stream at the point FX chains execute."""
    dims: tuple[int, int] | None = None
    if clip_source_dims is not None:
        dims = clip_source_dims.get(clip.id) or clip_source_dims.get(clip.source_path)
        if dims is None:
            try:
                dims = clip_source_dims.get(str(Path(clip.source_path).resolve()))
            except OSError:
                dims = None

    if dynamic_scale:
        if dims is not None and dims[0] > 0:
            return max(2, int(dims[0]))
        return max(2, int(canvas_w))

    static_tf = evaluate_clip_transform(clip, clip.timeline_start)
    target_w = max(2, math.ceil(canvas_w * static_tf.scale - 1e-6))
    target_h = max(2, math.ceil(canvas_h * static_tf.scale - 1e-6))
    if dims is not None and dims[0] > 0 and dims[1] > 0:
        fit = min(target_w / float(dims[0]), target_h / float(dims[1]))
        return max(2, int(round(dims[0] * fit)))
    return target_w


def build_atempo_factors(speed: float) -> list[float]:
    """Decompose an arbitrary positive playback speed into chained FFmpeg atempo factors in [0.5, 2.0]."""
    rem = float(speed)
    if rem <= 0.0 or abs(rem - 1.0) <= 1e-6:
        return []
    factors: list[float] = []
    while rem < 0.5 - 1e-9:
        factors.append(0.5)
        rem /= 0.5
    while rem > 2.0 + 1e-9:
        factors.append(2.0)
        rem /= 2.0
    if abs(rem - 1.0) > 1e-6:
        factors.append(rem)
    return factors


def build_atempo_chain(speed: float) -> str:
    """Return comma-separated FFmpeg atempo filters for speed, or '' for 1.0x."""
    factors = build_atempo_factors(speed)
    return ",".join(f"atempo={f:.6f}" for f in factors)


def _build_video_retime_filters(
    clip: Clip,
    fps: int,
    *,
    is_image: bool,
    pts_expr: str,
) -> list[str]:
    """Build deterministic trim + optional reverse + speed/minterpolate + timeline PTS chain."""
    if is_image:
        return [
            f"trim=start=0.000000:duration={clip.duration:.6f}",
            f"fps={fps}",
            f"setpts={pts_expr}",
        ]

    span = clip_source_span(clip, is_image=False)
    filters: list[str] = [
        f"trim=start={clip.source_in:.6f}:duration={span:.6f}",
        "setpts=PTS-STARTPTS",
    ]
    if clip.reversed:
        filters.extend(["reverse", "setpts=PTS-STARTPTS"])

    use_minterp = (
        clip.speed < 1.0 - 1e-4
        and clip.smooth_slow_mo is not SmoothSlowMoMode.OFF
    )
    if use_minterp:
        mi_mode = (
            "blend"
            if clip.smooth_slow_mo is SmoothSlowMoMode.FRAME_BLEND
            else "mci"
        )
        mi_opts = f"fps={fps}:mi_mode={mi_mode}"
        if mi_mode == "mci":
            mi_opts += ":mc_mode=aobmc:me_mode=bidir:vsbmc=1"
        filters.extend(
            [
                f"setpts=(PTS-STARTPTS)/{clip.speed:.6f}",
                f"minterpolate={mi_opts}",
                "tpad=stop=-1:stop_mode=clone",
                f"trim=duration={clip.duration:.6f}",
                f"fps={fps}",
                f"setpts={pts_expr}",
            ]
        )
    elif abs(clip.speed - 1.0) > 1e-4:
        filters.extend(
            [
                f"setpts=(PTS-STARTPTS)/{clip.speed:.6f}",
                f"fps={fps}",
                f"trim=duration={clip.duration:.6f}",
                f"setpts={pts_expr}",
            ]
        )
    else:
        filters.extend([f"fps={fps}", f"setpts={pts_expr}"])
    return filters


def _build_matte_retime_filters(
    clip: Clip,
    fps: int,
    *,
    matte_is_looped: bool,
    pts_expr: str,
) -> list[str]:
    """Build trim/reverse/speed chain for grayscale matte streams (without optical flow distortion)."""
    if matte_is_looped:
        return [
            f"trim=start=0.000000:duration={clip.duration:.6f}",
            f"fps={fps}",
            f"setpts={pts_expr}",
        ]
    span = clip_source_span(clip, is_image=False)
    filters: list[str] = [
        f"trim=start={clip.source_in:.6f}:duration={span:.6f}",
        "setpts=PTS-STARTPTS",
    ]
    if clip.reversed:
        filters.extend(["reverse", "setpts=PTS-STARTPTS"])
    if abs(clip.speed - 1.0) > 1e-4:
        filters.extend(
            [
                f"setpts=(PTS-STARTPTS)/{clip.speed:.6f}",
                "tpad=stop=-1:stop_mode=clone",
                f"trim=duration={clip.duration:.6f}",
                f"fps={fps}",
                f"setpts={pts_expr}",
            ]
        )
    else:
        filters.extend([f"fps={fps}", f"setpts={pts_expr}"])
    return filters


def _append_clip_color_and_fx_chains(
    source_label: str,
    out_label: str,
    clip: Clip,
    fx_stream_w: int,
    fps: int,
    step_idx: int,
    *,
    tag: str = "fx",
) -> list[str]:
    """Emit fast native FFmpeg 9.1 ColorGrade + VideoFx filterchains matching GLSL/CPU."""
    cg = clip.color_grade
    fx = clip.video_fx
    if cg.is_identity and fx.is_identity:
        return [f"[{source_label}]format=rgba[{out_label}]"]

    chains: list[str] = []
    cur = source_label
    pts_expr = f"PTS-STARTPTS+{clip.timeline_start:.6f}/TB"
    pfx = f"v_{tag}_{step_idx}"

    # 1. Expanded Color Grading (8-stage parity with CPU & GLSL, preserving alpha)
    if not cg.is_identity:
        # 1a. Sharpness (gbrap per-plane unsharp -> zero auto_scale, alpha untouched)
        if cg.sharpness > 1e-6:
            sharp_la = 1.5 * float(cg.sharpness)
            chains.extend(
                [
                    f"[{cur}]format=gbrap,extractplanes=r+g+b+a[{pfx}_sr0][{pfx}_sg0][{pfx}_sb0][{pfx}_sa0]",
                    f"[{pfx}_sr0]unsharp=lx=3:ly=3:la={sharp_la:.6f}[{pfx}_sr1]",
                    f"[{pfx}_sg0]unsharp=lx=3:ly=3:la={sharp_la:.6f}[{pfx}_sg1]",
                    f"[{pfx}_sb0]unsharp=lx=3:ly=3:la={sharp_la:.6f}[{pfx}_sb1]",
                    (
                        f"[{pfx}_sg1][{pfx}_sb1][{pfx}_sr1][{pfx}_sa0]"
                        f"mergeplanes=map0s=0:map0p=0:map1s=1:map1p=0:"
                        f"map2s=2:map2p=0:map3s=3:map3p=0:format=gbrap,format=rgba[{pfx}_shp]"
                    ),
                ]
            )
            cur = f"{pfx}_shp"

        inline_filters: list[str] = []
        bright_off = 0.25 * float(cg.brightness)
        gain = 2.0 ** float(cg.exposure)
        wb_r = 1.0 + 0.18 * float(cg.temperature) + 0.08 * float(cg.tint)
        wb_g = 1.0 - 0.14 * float(cg.tint)
        wb_b = 1.0 - 0.18 * float(cg.temperature) + 0.08 * float(cg.tint)
        has_tonal = abs(cg.highlights) > 1e-6 or abs(cg.shadows) > 1e-6
        has_pre_lut = (
            abs(bright_off) > 1e-6
            or abs(gain - 1.0) > 1e-6
            or abs(wb_r - 1.0) > 1e-6
            or abs(wb_g - 1.0) > 1e-6
            or abs(wb_b - 1.0) > 1e-6
            or (not has_tonal and abs(cg.contrast - 1.0) > 1e-6)
        )
        if has_pre_lut:
            def _ch_lut(wb_gain: float) -> str:
                v = "val/255.0"
                if abs(bright_off) > 1e-6:
                    v = f"clip({v}+({bright_off:.6f}),0,1)"
                if abs(gain - 1.0) > 1e-6:
                    v = f"clip(({v})*{gain:.6f},0,1)"
                if abs(wb_gain - 1.0) > 1e-6:
                    v = f"clip(({v})*{wb_gain:.6f},0,1)"
                if not has_tonal and abs(cg.contrast - 1.0) > 1e-6:
                    v = f"clip((({v})-0.5)*{cg.contrast:.6f}+0.5,0,1)"
                return f"clip(({v})*255.0,0,255)"

            inline_filters.append(
                f"lutrgb=r='{_ch_lut(wb_r)}':g='{_ch_lut(wb_g)}':b='{_ch_lut(wb_b)}'"
            )

        if has_tonal:
            hi_amt = 0.22 * float(cg.highlights)
            sh_amt = 0.22 * float(cg.shadows)
            lu = "(0.2126*r(X,Y)+0.7152*g(X,Y)+0.0722*b(X,Y))/255.0"
            dt = f"({sh_amt:.6f}*pow(1.0-{lu},2)+{hi_amt:.6f}*pow({lu},2))*255.0"
            inline_filters.append(
                f"geq=r='clip(r(X,Y)+{dt},0,255)':g='clip(g(X,Y)+{dt},0,255)':b='clip(b(X,Y)+{dt},0,255)':a='alpha(X,Y)'"
            )
            if abs(cg.contrast - 1.0) > 1e-6:
                lut_c = f"clip(((val/255.0-0.5)*{cg.contrast:.6f}+0.5)*255.0,0,255)"
                inline_filters.append(f"lutrgb=r='{lut_c}':g='{lut_c}':b='{lut_c}'")

        if abs(cg.saturation - 1.0) > 1e-6:
            s = float(cg.saturation)
            rr, rg, rb = 0.2126 * (1.0 - s) + s, 0.7152 * (1.0 - s), 0.0722 * (1.0 - s)
            gr, gg, gb = 0.2126 * (1.0 - s), 0.7152 * (1.0 - s) + s, 0.0722 * (1.0 - s)
            br, bg, bb = 0.2126 * (1.0 - s), 0.7152 * (1.0 - s), 0.0722 * (1.0 - s) + s
            inline_filters.append(
                f"colorchannelmixer=rr={rr:.6f}:rg={rg:.6f}:rb={rb:.6f}:"
                f"gr={gr:.6f}:gg={gg:.6f}:gb={gb:.6f}:"
                f"br={br:.6f}:bg={bg:.6f}:bb={bb:.6f}"
            )

        if inline_filters:
            cg_lbl = f"{pfx}_cg"
            chains.append(f"[{cur}]format=rgba,{','.join(inline_filters)}[{cg_lbl}]")
            cur = cg_lbl

        if cg.vignette > 1e-6:
            vig = float(cg.vignette)
            rad_e = "hypot(((X+0.5)/160.0-0.5)*2.0,((Y+0.5)/90.0-0.5)*2.0)"
            tv_e = f"clip(({rad_e}-0.35)/0.90,0,1)"
            vig_lum = f"round(255*(1.0-{vig:.6f}*pow({tv_e},2)*(3.0-2.0*{tv_e})))"
            chains.extend(
                [
                    f"[{cur}]format=rgba,split=2[{pfx}_vrgb][{pfx}_va0]",
                    f"[{pfx}_va0]alphaextract[{pfx}_va]",
                    f"[{pfx}_vrgb]format=gbrp[{pfx}_vgbr]",
                    (
                        f"color=c=white:s=160x90:r={fps}:d=0.04,format=gray,"
                        f"geq=lum='{vig_lum}',tpad=stop=-1:stop_mode=clone,"
                        f"trim=duration={clip.duration:.6f},fps={fps},setpts={pts_expr}[{pfx}_vm0]"
                    ),
                    f"[{pfx}_vm0][{pfx}_vgbr]scale2ref=flags=bilinear[{pfx}_vms][{pfx}_vgbr2]",
                    f"[{pfx}_vms]format=gbrp[{pfx}_vmgbr]",
                    f"[{pfx}_vgbr2][{pfx}_vmgbr]blend=all_mode=multiply:shortest=1,format=rgba[{pfx}_vvig]",
                    f"[{pfx}_vvig][{pfx}_va]alphamerge,format=rgba[{pfx}_vout]",
                ]
            )
            cur = f"{pfx}_vout"

    # 2. RGB Split
    if fx.rgb_split > 1e-6:
        dx = min(255, max(0, int(round(float(fx.rgb_split) * 0.025 * fx_stream_w))))
        if dx > 0:
            rs_lbl = f"{pfx}_rs"
            chains.append(f"[{cur}]format=rgba,rgbashift=rh={dx}:bh={-dx}:edge=smear[{rs_lbl}]")
            cur = rs_lbl

    # 3. 7-Tap Zoom Blur (aspect-safe scale + crop -> mix)
    if fx.zoom_blur > 1e-6:
        ntaps = 7
        max_shrink = 0.22 * float(fx.zoom_blur)
        split_lbls = "".join(f"[{pfx}_zbi_{i}]" for i in range(ntaps))
        chains.append(f"[{cur}]format=rgba,split={ntaps}{split_lbls}")
        mix_ins: list[str] = []
        for i in range(ntaps):
            s_i = max_shrink * (i / float(ntaps - 1))
            t_lbl = f"{pfx}_zbt_{i}"
            if s_i <= 1e-4:
                chains.append(f"[{pfx}_zbi_{i}]null[{t_lbl}]")
            else:
                z_i = 1.0 / (1.0 - s_i)
                chains.append(
                    f"[{pfx}_zbi_{i}]scale=w='max(2,round(iw*{z_i:.6f}))':h='max(2,round(ih*{z_i:.6f}))':flags=bilinear,"
                    f"crop=w='max(2,round(iw/{z_i:.6f}))':h='max(2,round(ih/{z_i:.6f}))':x='(iw-ow)/2':y='(ih-oh)/2'[{t_lbl}]"
                )
            mix_ins.append(f"[{t_lbl}]")
        zb_lbl = f"{pfx}_zb"
        chains.append(
            f"{''.join(mix_ins)}mix=inputs={ntaps}:weights='1 1 1 1 1 1 1',format=rgba[{zb_lbl}]"
        )
        cur = zb_lbl

    # 4. Glitch (clip-local 15 Hz 2x16 geq -> displace -> 2x360 cosine scanlines)
    if fx.glitch > 1e-6:
        g_amt = float(fx.glitch)
        mb = g_amt * 0.045 * fx_stream_w
        mc = g_amt * 0.015 * fx_stream_w
        scan_amp = 0.15 * g_amt
        b_expr = "mod(floor(T*15.0+0.001),64.0)"
        h1_expr = f"sin(({b_expr})*1.73+Y*2.17)"
        h2_expr = f"sin(({b_expr})*2.91-Y*1.37+1.1)"
        act_expr = f"gt(abs({h2_expr}),0.45)"
        bdx_e = f"round({mb:.4f}*({h1_expr})*({act_expr}))"
        cdx_e = f"round({mc:.4f}*(0.5+0.5*abs(sin(({b_expr})*2.31))))"
        scan_lum = f"round(255*(1.0-{scan_amp:.6f}*(0.5+0.5*sin(((Y+0.5)/360.0)*90.0*6.2831853))))"

        chains.extend(
            [
                f"[{cur}]format=rgba[{pfx}_gs0]",
                (
                    f"color=c=black:s=2x16:r={fps}:d={clip.duration:.6f},format=rgba,"
                    f"geq=r='128+clip(({bdx_e})-({cdx_e}),-127,127)':"
                    f"g='128+clip(({bdx_e}),-127,127)':"
                    f"b='128+clip(({bdx_e})+({cdx_e}),-127,127)':"
                    f"a='128+clip(({bdx_e}),-127,127)',"
                    f"setpts={pts_expr}[{pfx}_gxm0]"
                ),
                (
                    f"color=c=black:s=2x2:r={fps}:d=0.04,format=rgba,"
                    f"geq=r=128:g=128:b=128:a=128,tpad=stop=-1:stop_mode=clone,"
                    f"trim=duration={clip.duration:.6f},fps={fps},setpts={pts_expr}[{pfx}_gym0]"
                ),
                f"[{pfx}_gxm0][{pfx}_gs0]scale2ref=flags=neighbor[{pfx}_gxm][{pfx}_gs1]",
                f"[{pfx}_gym0][{pfx}_gs1]scale2ref=flags=neighbor[{pfx}_gym][{pfx}_gs2]",
                f"[{pfx}_gs2][{pfx}_gxm][{pfx}_gym]displace=edge=smear,format=rgba,split=2[{pfx}_gdrgb][{pfx}_gda0]",
                f"[{pfx}_gda0]alphaextract[{pfx}_gda]",
                f"[{pfx}_gdrgb]format=gbrp[{pfx}_gdgbr]",
                (
                    f"color=c=white:s=2x360:r={fps}:d=0.04,format=gray,"
                    f"geq=lum='{scan_lum}',tpad=stop=-1:stop_mode=clone,"
                    f"trim=duration={clip.duration:.6f},fps={fps},setpts={pts_expr}[{pfx}_gsc0]"
                ),
                f"[{pfx}_gsc0][{pfx}_gdgbr]scale2ref=flags=bilinear[{pfx}_gscs][{pfx}_gdgbr2]",
                f"[{pfx}_gscs]format=gbrp[{pfx}_gscgbr]",
                f"[{pfx}_gdgbr2][{pfx}_gscgbr]blend=all_mode=multiply:shortest=1,format=rgba[{pfx}_gdscan]",
                f"[{pfx}_gdscan][{pfx}_gda]alphamerge,format=rgba[{pfx}_gout]",
            ]
        )
        cur = f"{pfx}_gout"

    # Rename final stream cleanly to out_label.
    if cur != out_label:
        last = chains[-1]
        assert last.endswith(f"[{cur}]")
        chains[-1] = last[: -len(f"[{cur}]")] + f"[{out_label}]"
    return chains


def _build_clip_scale_rotate_filter(
    motion: _ClipMotionSpec,
    canvas_w: int,
    canvas_h: int,
    target_w: int,
    target_h: int,
) -> str:
    """Return scale (+ optional rotate with static pre-scale ordering for dynamic scale) filter string."""
    if motion.rot_rad_expr_t is None:
        if motion.dynamic_scale and motion.w_expr is not None and motion.h_expr is not None:
            return f"scale=w='{motion.w_expr}':h='{motion.h_expr}':force_original_aspect_ratio=decrease:eval=frame"
        return f"scale=w={target_w}:h={target_h}:force_original_aspect_ratio=decrease"

    rot_part = (
        f"format=rgba,rotate=a='{motion.rot_rad_expr_t}':"
        f"ow='hypot(iw,ih)':oh='hypot(iw,ih)':fillcolor=0x00000000:bilinear=1"
    )
    if motion.dynamic_scale and motion.scale_expr_t is not None:
        ref_w = max(2, math.ceil(canvas_w * motion.s_ref - 1e-6))
        ref_h = max(2, math.ceil(canvas_h * motion.s_ref - 1e-6))
        return (
            f"scale=w={ref_w}:h={ref_h}:force_original_aspect_ratio=decrease,"
            f"{rot_part},"
            f"scale=w='max(2,round(iw*({motion.scale_expr_t})/{motion.s_ref:.6f}))':"
            f"h='max(2,round(ih*({motion.scale_expr_t})/{motion.s_ref:.6f}))':flags=bilinear:eval=frame"
        )
    return f"scale=w={target_w}:h={target_h}:force_original_aspect_ratio=decrease,{rot_part}"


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
    clip_source_dims: Mapping[str, tuple[int, int]] | None = None,
) -> list[str]:
    """Build the trim, fps normalization, scale, rotate, color/FX, and opacity filter chains."""
    pts_expr = f"PTS-STARTPTS+{clip.timeline_start:.6f}/TB"
    static_tf = evaluate_clip_transform(clip, clip.timeline_start)
    target_w = max(2, math.ceil(canvas_w * static_tf.scale - 1e-6))
    target_h = max(2, math.ceil(canvas_h * static_tf.scale - 1e-6))
    has_fx = not (clip.color_grade.is_identity and clip.video_fx.is_identity)
    retime_chain = ",".join(_build_video_retime_filters(clip, fps, is_image=is_image, pts_expr=pts_expr))

    scale_filter = _build_clip_scale_rotate_filter(motion, canvas_w, canvas_h, target_w, target_h)
    needs_pre_rgba = motion.dynamic_scale or (motion.rot_rad_expr_t is not None)

    if has_fx:
        fx_w = _resolve_fx_stream_width(
            clip,
            canvas_w,
            canvas_h,
            dynamic_scale=motion.dynamic_scale or (motion.rot_rad_expr_t is not None),
            clip_source_dims=clip_source_dims,
        )
        if needs_pre_rgba:
            chains = [
                f"[{input_index}:v]{retime_chain},format=rgba[v_fx_in_{step_idx}]"
            ]
            chains.extend(
                _append_clip_color_and_fx_chains(
                    f"v_fx_in_{step_idx}",
                    f"v_fx_out_{step_idx}",
                    clip,
                    fx_w,
                    fps,
                    step_idx,
                    tag=f"v{step_idx}",
                )
            )
            if apply_opacity and motion.op_expr_T is not None:
                chains.extend(
                    [
                        f"[v_fx_out_{step_idx}]split=2[v_crgb_{step_idx}][v_ca0_{step_idx}]",
                        f"color=c=black:s=2x2:r={fps}:d={clip.duration:.6f},"
                        f"setpts={pts_expr},format=gray,"
                        f"geq=lum='round(255*clip({motion.op_expr_T},0,1))'[v_op_s_{step_idx}]",
                        f"[v_ca0_{step_idx}]alphaextract[v_caraw_{step_idx}]",
                        f"[v_op_s_{step_idx}][v_caraw_{step_idx}]scale2ref=flags=neighbor[v_op_m_{step_idx}][v_caref_{step_idx}]",
                        f"[v_caref_{step_idx}][v_op_m_{step_idx}]blend=all_mode=multiply[v_camod_{step_idx}]",
                        f"[v_crgb_{step_idx}][v_camod_{step_idx}]alphamerge,{scale_filter},format=rgba[{out_label}]",
                    ]
                )
            else:
                op_str = (
                    f"colorchannelmixer=aa={motion.static_opacity:.6f},"
                    if (apply_opacity and motion.static_opacity < 1.0)
                    else ""
                )
                chains.append(f"[v_fx_out_{step_idx}]{op_str}{scale_filter},format=rgba[{out_label}]")
            return chains

        chains = [
            f"[{input_index}:v]{retime_chain},{scale_filter},format=rgba[v_fx_in_{step_idx}]"
        ]
        chains.extend(
            _append_clip_color_and_fx_chains(
                f"v_fx_in_{step_idx}",
                f"v_fx_out_{step_idx}",
                clip,
                fx_w,
                fps,
                step_idx,
                tag=f"v{step_idx}",
            )
        )
        if apply_opacity and motion.op_expr_T is not None:
            chains.extend(
                [
                    f"[v_fx_out_{step_idx}]split=2[v_crgb_{step_idx}][v_ca0_{step_idx}]",
                    f"color=c=black:s=2x2:r={fps}:d={clip.duration:.6f},"
                    f"setpts={pts_expr},format=gray,"
                    f"geq=lum='round(255*clip({motion.op_expr_T},0,1))'[v_op_s_{step_idx}]",
                    f"[v_ca0_{step_idx}]alphaextract[v_caraw_{step_idx}]",
                    f"[v_op_s_{step_idx}][v_caraw_{step_idx}]scale2ref=flags=neighbor[v_op_m_{step_idx}][v_caref_{step_idx}]",
                    f"[v_caref_{step_idx}][v_op_m_{step_idx}]blend=all_mode=multiply[v_camod_{step_idx}]",
                    f"[v_crgb_{step_idx}][v_camod_{step_idx}]alphamerge,format=rgba[{out_label}]",
                ]
            )
        elif apply_opacity and motion.static_opacity < 1.0:
            chains.append(
                f"[v_fx_out_{step_idx}]colorchannelmixer=aa={motion.static_opacity:.6f}[{out_label}]"
            )
        else:
            last = chains[-1]
            chains[-1] = last[: -len(f"[v_fx_out_{step_idx}]")] + f"[{out_label}]"
        return chains

    if apply_opacity and motion.op_expr_T is not None:
        # Modulate alpha before dynamic scaling/rotation via a PTS-aligned 2x2 geq mask + scale2ref + multiply.
        chains = [
            f"[{input_index}:v]{retime_chain},format=rgba,split=2[v_crgb_{step_idx}][v_ca0_{step_idx}]",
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
        f"[{input_index}:v]{retime_chain}",
    ]
    if needs_pre_rgba:
        # Convert to rgba BEFORE rotate/dynamic scale so corners stay transparent and odd dims never fail.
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
    """Scale and optionally rotate an already-trimmed/alphamerged RGBA source stream with opacity."""
    pts_expr = f"PTS-STARTPTS+{clip.timeline_start:.6f}/TB"
    static_tf = evaluate_clip_transform(clip, clip.timeline_start)
    target_w = max(2, math.ceil(canvas_w * static_tf.scale - 1e-6))
    target_h = max(2, math.ceil(canvas_h * static_tf.scale - 1e-6))

    scale_filter = _build_clip_scale_rotate_filter(motion, canvas_w, canvas_h, target_w, target_h)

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
    clip_source_dims: Mapping[str, tuple[int, int]] | None = None,
) -> tuple[list[str], bool]:
    """Build cutout + optional neon-outline/glow chains; returns (chains, is_full_canvas)."""
    pts_expr = f"PTS-STARTPTS+{clip.timeline_start:.6f}/TB"
    lo = float(clip.cutout.matte_threshold) - 0.1
    has_fx = not (clip.color_grade.is_identity and clip.video_fx.is_identity)
    fg_retime = ",".join(_build_video_retime_filters(clip, fps, is_image=is_image, pts_expr=pts_expr))
    mt_retime = ",".join(
        _build_matte_retime_filters(clip, fps, matte_is_looped=matte_is_looped, pts_expr=pts_expr)
    )

    chains: list[str] = [
        f"[{input_index}:v]{fg_retime},format=rgb24[v_c_fg0_{step_idx}]",
        f"[{matte_index}:v]{mt_retime},format=gray[v_c_mt0_{step_idx}]",
        f"[v_c_mt0_{step_idx}][v_c_fg0_{step_idx}]scale2ref=flags=bilinear[v_c_mtref_{step_idx}][v_c_fgref_{step_idx}]",
        f"[v_c_mtref_{step_idx}]format=gray,lut=y='clip((val/255.0-{lo:.6f})/0.2,0,1)*255'[v_c_mth_{step_idx}]",
    ]
    fg_label = f"v_c_fgref_{step_idx}"
    if has_fx:
        fx_w = _resolve_fx_stream_width(
            clip,
            canvas_w,
            canvas_h,
            dynamic_scale=True,
            clip_source_dims=clip_source_dims,
        )
        chains.extend(
            _append_clip_color_and_fx_chains(
                fg_label,
                f"v_c_fgfx_{step_idx}",
                clip,
                fx_w,
                fps,
                step_idx,
                tag=f"cut{step_idx}",
            )
        )
        fg_label = f"v_c_fgfx_{step_idx}"

    if not clip.cutout.outline_enabled:
        chains.append(
            f"[{fg_label}][v_c_mth_{step_idx}]alphamerge,format=rgba[v_c_cut_{step_idx}]"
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
    scale_filter = _build_clip_scale_rotate_filter(motion, canvas_w, canvas_h, target_w, target_h)
    eval_suffix = ":eval=frame" if motion.dynamic_overlay else ""

    if clip.cutout.remove_background:
        chains.append(
            f"[{fg_label}][v_c_mth_{step_idx}]alphamerge,format=rgba,"
            f"{scale_filter},format=rgba[v_c_subjs_{step_idx}]"
        )
    else:
        chains.append(f"[{fg_label}]split=2[v_c_fga_{step_idx}][v_c_fgb_{step_idx}]")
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
    rot_rad_expr_t: str | None = None
    scale_expr_t: str | None = None
    r_expr_T: str | None = None
    g_expr_T: str | None = None
    b_expr_T: str | None = None


def _resolve_callout_motion_exprs(
    callout: CanvasCallout,
    project: Project,
) -> _CalloutMotionSpec:
    """Return scale, rotate, tint, overlay, and opacity expressions for callouts."""
    resolved = resolve_callout_attachment(callout, project)
    clip_has_motion = resolved is not None and len(resolved[1].keyframes) > 1
    callout_has_motion = len(callout.keyframes) > 1

    r_expr_T: str | None = None
    g_expr_T: str | None = None
    b_expr_T: str | None = None
    if callout_has_animated_text_color(callout):
        color_kfs = [kf for kf in callout.keyframes if kf.text_color is not None]
        pts_rgb = [
            (callout.timeline_start + kf.time_offset, *parse_hex_rgb(str(kf.text_color)))
            for kf in color_kfs
        ]
        r_expr_T = _build_piecewise_linear_expr([(t, float(r)) for t, r, _, _ in pts_rgb], time_var="T")
        g_expr_T = _build_piecewise_linear_expr([(t, float(g)) for t, _, g, _ in pts_rgb], time_var="T")
        b_expr_T = _build_piecewise_linear_expr([(t, float(b)) for t, _, _, b in pts_rgb], time_var="T")

    if not clip_has_motion and not callout_has_motion:
        st = evaluate_callout_state(callout, project, callout.timeline_start)
        assert st is not None
        rot_rad_expr_t = (
            f"{math.radians(st.rotation_deg):.8f}" if abs(st.rotation_deg) >= 1e-6 else None
        )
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
            rot_rad_expr_t=rot_rad_expr_t,
            scale_expr_t=None,
            r_expr_T=r_expr_T,
            g_expr_T=g_expr_T,
            b_expr_T=b_expr_T,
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

    clip_rot_dynamic = (
        clip_has_motion
        and resolved is not None
        and (
            max(kf.rotation_deg for kf in resolved[1].keyframes)
            - min(kf.rotation_deg for kf in resolved[1].keyframes)
        )
        >= 1e-6
    )

    if clip_rot_dynamic and resolved is not None:
        _track, clip = resolved
        clip_kfs = clip.keyframes
        c_pts = [(clip.timeline_start + kf.time_offset, kf) for kf in clip_kfs]
        cx_expr = _build_piecewise_linear_expr([(t, kf.offset_x) for t, kf in c_pts], time_var="t")
        cy_expr = _build_piecewise_linear_expr([(t, kf.offset_y) for t, kf in c_pts], time_var="t")
        cs_expr = _build_piecewise_linear_expr([(t, kf.scale) for t, kf in c_pts], time_var="t")
        crot_rad = _build_piecewise_linear_expr(
            [(t, math.radians(kf.rotation_deg)) for t, kf in c_pts],
            time_var="t",
        )
        if callout_has_motion:
            l_pts = [(callout.timeline_start + kf.time_offset, kf) for kf in callout.keyframes]
            lx_expr = _build_piecewise_linear_expr([(t, kf.offset_x) for t, kf in l_pts], time_var="t")
            ly_expr = _build_piecewise_linear_expr([(t, kf.offset_y) for t, kf in l_pts], time_var="t")
            ls_expr = _build_piecewise_linear_expr([(t, kf.scale) for t, kf in l_pts], time_var="t")
            lrot_rad = _build_piecewise_linear_expr(
                [(t, math.radians(kf.rotation_deg)) for t, kf in l_pts],
                time_var="t",
            )
            scale_expr_t = f"max(0.0001,({cs_expr})*({ls_expr}))"
            rot_rad_expr_t = f"(({crot_rad})+({lrot_rad}))"
        else:
            local_tf = evaluate_callout_local_transform(callout, callout.timeline_start)
            lx_expr = _fmt_expr_float(local_tf.offset_x)
            ly_expr = _fmt_expr_float(local_tf.offset_y)
            ls_val = max(1e-4, local_tf.scale)
            scale_expr_t = f"max(0.0001,({cs_expr})*{_fmt_expr_float(ls_val)})"
            if abs(local_tf.rotation_deg) >= 1e-6:
                rot_rad_expr_t = f"(({crot_rad})+{math.radians(local_tf.rotation_deg):.8f})"
            else:
                rot_rad_expr_t = crot_rad

        ox_expr = (
            f"({cx_expr})+({lx_expr})*({cs_expr})*cos({crot_rad})"
            f"-({ly_expr})*({cs_expr})*sin({crot_rad})"
        )
        oy_expr = (
            f"({cy_expr})+({lx_expr})*({cs_expr})*sin({crot_rad})"
            f"+({ly_expr})*({cs_expr})*cos({crot_rad})"
        )
        ops = []
        for kt in dedup_times:
            local_op = evaluate_callout_local_opacity(callout, kt)
            clip_op = evaluate_clip_opacity(clip, kt)
            ops.append(min(1.0, max(0.0, local_op * clip_op)))
        dynamic_opacity = (max(ops) - min(ops)) >= 1e-6
        op_expr_T = (
            _build_piecewise_linear_expr(list(zip(dedup_times, ops)), time_var="T")
            if dynamic_opacity
            else None
        )
        st0 = evaluate_callout_state(callout, project, callout.timeline_start)
        assert st0 is not None
        return _CalloutMotionSpec(
            w_expr=f"max(2,round(iw*({scale_expr_t})))",
            h_expr=f"max(2,round(ih*({scale_expr_t})))",
            x_expr=f"'((W-w)/2+({ox_expr}))'",
            y_expr=f"'((H-h)/2+({oy_expr}))'",
            dynamic_scale=True,
            dynamic_overlay=True,
            static_scale=st0.scale,
            static_opacity=ops[0],
            op_expr_T=op_expr_T,
            rot_rad_expr_t=rot_rad_expr_t,
            scale_expr_t=scale_expr_t,
            r_expr_T=r_expr_T,
            g_expr_T=g_expr_T,
            b_expr_T=b_expr_T,
        )

    scales: list[float] = []
    xs: list[float] = []
    ys: list[float] = []
    ops: list[float] = []
    rots: list[float] = []
    for kt in dedup_times:
        local_tf = evaluate_callout_local_transform(callout, kt)
        local_op = evaluate_callout_local_opacity(callout, kt)
        if resolved is not None:
            _track, clip = resolved
            clip_tf = evaluate_clip_transform(clip, kt)
            clip_op = evaluate_clip_opacity(clip, kt)
            scales.append(max(1e-4, local_tf.scale * clip_tf.scale))
            if abs(clip_tf.rotation_deg) >= 1e-9:
                theta = math.radians(clip_tf.rotation_deg)
                cos_t = math.cos(theta)
                sin_t = math.sin(theta)
                lx = local_tf.offset_x * clip_tf.scale
                ly = local_tf.offset_y * clip_tf.scale
                xs.append(clip_tf.offset_x + (lx * cos_t - ly * sin_t))
                ys.append(clip_tf.offset_y + (lx * sin_t + ly * cos_t))
            else:
                xs.append(clip_tf.offset_x + local_tf.offset_x * clip_tf.scale)
                ys.append(clip_tf.offset_y + local_tf.offset_y * clip_tf.scale)
            ops.append(min(1.0, max(0.0, local_op * clip_op)))
            rots.append(clip_tf.rotation_deg + local_tf.rotation_deg)
        else:
            scales.append(max(1e-4, local_tf.scale))
            xs.append(local_tf.offset_x)
            ys.append(local_tf.offset_y)
            ops.append(min(1.0, max(0.0, local_op)))
            rots.append(local_tf.rotation_deg)

    dynamic_scale = (max(scales) - min(scales)) >= 1e-6
    dynamic_x = (max(xs) - min(xs)) >= 1e-6
    dynamic_y = (max(ys) - min(ys)) >= 1e-6
    dynamic_opacity = (max(ops) - min(ops)) >= 1e-6
    dynamic_rot = (max(rots) - min(rots)) >= 1e-6

    rot_rad_expr_t: str | None
    if dynamic_rot:
        rot_rad_expr_t = _build_piecewise_linear_expr(
            [(kt, math.radians(r)) for kt, r in zip(dedup_times, rots)],
            time_var="t",
        )
    elif abs(rots[0]) >= 1e-6:
        rot_rad_expr_t = f"{math.radians(rots[0]):.8f}"
    else:
        rot_rad_expr_t = None

    w_expr: str | None = None
    h_expr: str | None = None
    scale_expr_t: str | None = None
    if dynamic_scale:
        scale_expr_t = _build_piecewise_linear_expr(
            list(zip(dedup_times, scales)),
            time_var="t",
        )
        w_expr = f"max(2,round(iw*({scale_expr_t})))"
        h_expr = f"max(2,round(ih*({scale_expr_t})))"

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
        dynamic_overlay=dynamic_scale or dynamic_x or dynamic_y or (rot_rad_expr_t is not None),
        static_scale=scales[0],
        static_opacity=ops[0],
        op_expr_T=op_expr_T,
        rot_rad_expr_t=rot_rad_expr_t,
        scale_expr_t=scale_expr_t,
        r_expr_T=r_expr_T,
        g_expr_T=g_expr_T,
        b_expr_T=b_expr_T,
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
    mask_input_index: int | None = None,
) -> list[str]:
    """Build PTS-aligned trim, optional 2-layer RGB tinting, rotation, scale, and opacity chains."""
    pts_expr = f"PTS-STARTPTS+{callout.timeline_start:.6f}/TB"
    rot_filter = (
        f"rotate=a='{motion.rot_rad_expr_t}':"
        f"ow='hypot(iw,ih)':oh='hypot(iw,ih)':fillcolor=0x00000000:bilinear=1"
        if motion.rot_rad_expr_t is not None
        else None
    )

    post_parts: list[str] = []
    if rot_filter is None:
        if motion.dynamic_scale and motion.w_expr is not None and motion.h_expr is not None:
            post_parts.append(
                f"scale=w='{motion.w_expr}':h='{motion.h_expr}':flags=bilinear:eval=frame"
            )
        elif abs(motion.static_scale - 1.0) >= 1e-6:
            post_parts.append(
                f"scale=w='max(2,round(iw*{motion.static_scale:.6f}))':"
                f"h='max(2,round(ih*{motion.static_scale:.6f}))':flags=bilinear"
            )
    else:
        if motion.dynamic_scale and motion.w_expr is not None and motion.h_expr is not None:
            post_parts.append(rot_filter)
            post_parts.append(
                f"scale=w='{motion.w_expr}':h='{motion.h_expr}':flags=bilinear:eval=frame"
            )
        elif abs(motion.static_scale - 1.0) >= 1e-6:
            post_parts.append(
                f"scale=w='max(2,round(iw*{motion.static_scale:.6f}))':"
                f"h='max(2,round(ih*{motion.static_scale:.6f}))':flags=bilinear"
            )
            post_parts.append(rot_filter)
        else:
            post_parts.append(rot_filter)

    post_chain = ",".join([*post_parts, "format=rgba"]) if post_parts else "format=rgba"

    chains: list[str] = []
    has_color_tint = (
        mask_input_index is not None
        and motion.r_expr_T is not None
        and motion.g_expr_T is not None
        and motion.b_expr_T is not None
    )
    if has_color_tint:
        base_ready = f"c_tinted_{step_idx}"
        chains.extend(
            [
                f"[{input_index}:v]trim=start=0.000000:duration={callout.duration:.6f},"
                f"fps={fps},setpts={pts_expr},format=rgba[c_bd_{step_idx}]",
                f"[{mask_input_index}:v]trim=start=0.000000:duration={callout.duration:.6f},"
                f"fps={fps},setpts={pts_expr},format=rgba,split=2[c_mrgb_{step_idx}][c_ma0_{step_idx}]",
                f"[c_ma0_{step_idx}]alphaextract[c_ma_{step_idx}]",
                f"color=c=black:s=2x2:r={fps}:d={callout.duration:.6f},"
                f"setpts={pts_expr},format=rgb24,"
                f"geq=r='round(clip({motion.r_expr_T},0,255))':"
                f"g='round(clip({motion.g_expr_T},0,255))':"
                f"b='round(clip({motion.b_expr_T},0,255))'[c_col_{step_idx}]",
                f"[c_col_{step_idx}][c_mrgb_{step_idx}]scale2ref=flags=neighbor[c_col_s_{step_idx}][c_mref_{step_idx}]",
                f"[c_mref_{step_idx}]format=gbrp[c_mg_{step_idx}]",
                f"[c_col_s_{step_idx}]format=gbrp[c_cg_{step_idx}]",
                f"[c_mg_{step_idx}][c_cg_{step_idx}]blend=all_mode=multiply,format=rgba[c_tint_rgb_{step_idx}]",
                f"[c_tint_rgb_{step_idx}][c_ma_{step_idx}]alphamerge,format=rgba[c_glyph_{step_idx}]",
                f"[c_bd_{step_idx}][c_glyph_{step_idx}]overlay=format=rgb,format=rgba[{base_ready}]",
            ]
        )
        src_prefix = f"[{base_ready}]"
    else:
        src_prefix = (
            f"[{input_index}:v]trim=start=0.000000:duration={callout.duration:.6f},"
            f"fps={fps},setpts={pts_expr},format=rgba,"
        )

    if apply_opacity and motion.op_expr_T is not None:
        chains.append(f"{src_prefix}split=2[v_crgb_{step_idx}][v_ca0_{step_idx}]")
        chains.extend(
            [
                f"color=c=black:s=2x2:r={fps}:d={callout.duration:.6f},"
                f"setpts={pts_expr},format=gray,"
                f"geq=lum='round(255*clip({motion.op_expr_T},0,1))'[v_op_s_{step_idx}]",
                f"[v_ca0_{step_idx}]alphaextract[v_caraw_{step_idx}]",
                f"[v_op_s_{step_idx}][v_caraw_{step_idx}]scale2ref=flags=neighbor[v_op_m_{step_idx}][v_caref_{step_idx}]",
                f"[v_caref_{step_idx}][v_op_m_{step_idx}]blend=all_mode=multiply[v_camod_{step_idx}]",
                f"[v_crgb_{step_idx}][v_camod_{step_idx}]alphamerge,{post_chain}[{out_label}]",
            ]
        )
        return chains

    if has_color_tint:
        prefix = src_prefix
        parts: list[str] = []
    else:
        prefix = ""
        parts = [src_prefix.rstrip(",")]
    if apply_opacity and motion.static_opacity < 1.0:
        parts.append(f"colorchannelmixer=aa={motion.static_opacity:.6f}")
    if post_parts or has_color_tint or (apply_opacity and motion.static_opacity < 1.0):
        parts.append(post_chain)
    chains.append(f"{prefix}{','.join(parts)}[{out_label}]")
    return chains


def build_filter_complex(
    project: Project,
    *,
    callout_images: Mapping[str, Path | str] | None = None,
    callout_mask_images: Mapping[str, Path | str] | None = None,
    clip_source_dims: Mapping[str, tuple[int, int]] | None = None,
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
                    clip_source_dims=clip_source_dims,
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
                        clip_source_dims=clip_source_dims,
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
                        clip_source_dims=clip_source_dims,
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
            mask_path = callout_mask_images.get(callout.id) if callout_mask_images else None
            m_idx = (
                register_image_input(str(mask_path), callout.duration)
                if mask_path is not None
                else None
            )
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
                        mask_input_index=m_idx,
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
                        mask_input_index=m_idx,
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
            span = clip_source_span(clip, is_image=False)
            vol_filter = f",volume={clip.volume:.6f}" if clip.volume != 1.0 else ""
            delay_ms = round(clip.timeline_start * 1000.0)
            delay_filter = f",adelay={delay_ms}:all=1" if delay_ms > 0 else ""

            a_parts = [
                f"atrim=start={clip.source_in:.6f}:duration={span:.6f}",
                "asetpts=PTS-STARTPTS",
                "aresample=48000",
                "aformat=sample_fmts=fltp:channel_layouts=stereo",
            ]
            if clip.reversed:
                a_parts.extend(["areverse", "asetpts=PTS-STARTPTS"])
            if abs(clip.speed - 1.0) > 1e-6:
                if clip.preserve_pitch:
                    atempo_chain = build_atempo_chain(clip.speed)
                    if atempo_chain:
                        a_parts.append(atempo_chain)
                else:
                    rate_hz = max(4000, int(round(48000.0 * float(clip.speed))))
                    a_parts.extend([f"asetrate={rate_hz}", "aresample=48000"])
            a_parts.extend(
                [
                    f"atrim=duration={clip.duration:.6f}",
                    "asetpts=PTS-STARTPTS",
                ]
            )
            chains.append(
                f"[{in_idx}:a]{','.join(a_parts)}{vol_filter}{delay_filter}[{label}]"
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
    callout_mask_images: Mapping[str, Path | str] | None = None,
    clip_source_dims: Mapping[str, tuple[int, int]] | None = None,
) -> list[str]:
    """Assemble the full FFmpeg CLI argument vector for exporting a Project to MP4."""
    if video_encoder not in SUPPORTED_VIDEO_ENCODERS:
        raise ValueError(
            f"Unsupported video_encoder {video_encoder!r}; expected one of {SUPPORTED_VIDEO_ENCODERS}"
        )

    ffmpeg_exe = Path(ffmpeg_bin) if ffmpeg_bin is not None else find_ffmpeg()
    spec = build_filter_complex(
        project,
        callout_images=callout_images,
        callout_mask_images=callout_mask_images,
        clip_source_dims=clip_source_dims,
    )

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
