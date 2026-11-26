"""Deterministic FFmpeg filter_complex compiler for multi-layer compositing and audio mix."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from layercut.core.media_probe import IMAGE_EXTENSIONS
from layercut.core.models import BlendMode, Clip, Project, TrackKind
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


def _offset_expr(axis_expr: str, offset: float) -> str:
    if offset == 0.0:
        return axis_expr
    return f"{axis_expr}{offset:+g}"


def _prepare_video_clip_chain(
    clip: Clip,
    input_index: int,
    canvas_w: int,
    canvas_h: int,
    fps: int,
    out_label: str,
    *,
    is_image: bool,
    apply_opacity: bool,
) -> str:
    """Build the trim, fps normalization, scale, and optional opacity chain for one clip."""
    trim_start = 0.0 if is_image else clip.source_in
    target_w = max(2, math.ceil(canvas_w * clip.transform.scale - 1e-6))
    target_h = max(2, math.ceil(canvas_h * clip.transform.scale - 1e-6))

    parts = [
        f"[{input_index}:v]"
        f"trim=start={trim_start:.6f}:duration={clip.duration:.6f}",
        f"fps={fps}",
        f"setpts=PTS-STARTPTS+{clip.timeline_start:.6f}/TB",
        f"scale=w={target_w}:h={target_h}:force_original_aspect_ratio=decrease",
        "format=rgba",
    ]
    if apply_opacity and clip.opacity < 1.0:
        parts.append(f"colorchannelmixer=aa={clip.opacity:.6f}")

    return f"{','.join(parts)}[{out_label}]"


def build_filter_complex(project: Project) -> FilterGraphSpec:
    """Compile a Project into a deterministic RGB filter_complex graph and 48kHz audio mix."""
    total_duration = project.duration
    if total_duration <= 0.0:
        raise ValueError("Cannot build export filter_complex for an empty or zero-duration project")

    canvas_w, canvas_h = project.resolution.dimensions
    fps = project.fps

    input_args: list[str] = []
    chains: list[str] = []
    next_input_idx = 0

    def register_input(clip: Clip, *, is_image: bool) -> int:
        nonlocal next_input_idx
        idx = next_input_idx
        next_input_idx += 1
        if is_image:
            input_args.extend(
                [
                    "-loop",
                    "1",
                    "-framerate",
                    str(fps),
                    "-t",
                    f"{clip.duration:.6f}",
                    "-i",
                    clip.source_path,
                ]
            )
        else:
            input_args.extend(["-i", clip.source_path])
        return idx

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

            x_expr = _offset_expr("(W-w)/2", clip.transform.offset_x)
            y_expr = _offset_expr("(H-h)/2", clip.transform.offset_y)
            enable_expr = f"gte(t,{clip.timeline_start:.6f})*lt(t,{clip.timeline_end:.6f})"

            ff_mode = FFMPEG_BLEND_MODES[clip.blend_mode]
            if ff_mode is None:
                chains.append(
                    _prepare_video_clip_chain(
                        clip,
                        in_idx,
                        canvas_w,
                        canvas_h,
                        fps,
                        clip_label,
                        is_image=is_image,
                        apply_opacity=True,
                    )
                )
                chains.append(
                    f"[{base_in}][{clip_label}]"
                    f"overlay=x={x_expr}:y={y_expr}:format=rgb:eof_action=pass:enable='{enable_expr}',"
                    f"format=rgba[{base_out}]"
                )
            else:
                # Place full-alpha clip onto a full-duration transparent canvas so timestamps and
                # outside-bounds pixels are transparent, blend in planar RGB (gbrp) with base as
                # input 0 (A) and top as input 1 (B) for GLSL overlay parity, then re-attach alpha.
                chains.append(
                    _prepare_video_clip_chain(
                        clip,
                        in_idx,
                        canvas_w,
                        canvas_h,
                        fps,
                        clip_label,
                        is_image=is_image,
                        apply_opacity=False,
                    )
                )
                chains.append(
                    f"color=c=black@0.0:s={canvas_w}x{canvas_h}:r={fps}:d={total_duration:.6f},"
                    f"format=rgba[v_lbg_{k}]"
                )
                chains.append(
                    f"[v_lbg_{k}][{clip_label}]"
                    f"overlay=x={x_expr}:y={y_expr}:format=rgb:eof_action=pass:enable='{enable_expr}',"
                    f"format=rgba,split=2[v_lrgb_{k}][v_la_src_{k}]"
                )
                chains.append(f"[{base_in}]split=2[v_bblend_src_{k}][v_bkeep_{k}]")
                chains.append(f"[v_bblend_src_{k}]format=gbrp[v_bblend_{k}]")
                chains.append(f"[v_lrgb_{k}]format=gbrp[v_tblend_{k}]")
                chains.append(
                    f"[v_bblend_{k}][v_tblend_{k}]blend=all_mode={ff_mode},format=rgba[v_blended_rgb_{k}]"
                )
                chains.append(f"[v_la_src_{k}]alphaextract[v_la_{k}]")
                opacity_suffix = (
                    f",colorchannelmixer=aa={clip.opacity:.6f}" if clip.opacity < 1.0 else ""
                )
                chains.append(
                    f"[v_blended_rgb_{k}][v_la_{k}]alphamerge{opacity_suffix}[v_blended_rgba_{k}]"
                )
                chains.append(
                    f"[v_bkeep_{k}][v_blended_rgba_{k}]overlay=format=rgb,format=rgba[{base_out}]"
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
) -> list[str]:
    """Assemble the full FFmpeg CLI argument vector for exporting a Project to MP4."""
    if video_encoder not in SUPPORTED_VIDEO_ENCODERS:
        raise ValueError(
            f"Unsupported video_encoder {video_encoder!r}; expected one of {SUPPORTED_VIDEO_ENCODERS}"
        )

    ffmpeg_exe = Path(ffmpeg_bin) if ffmpeg_bin is not None else find_ffmpeg()
    spec = build_filter_complex(project)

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
