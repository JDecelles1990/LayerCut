"""Pure-Python timeline editing operations, overlap prevention, and track helpers."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from layercut.core.media_probe import MediaInfo
from layercut.core.models import (
    DEFAULT_FONT_FAMILY,
    MAX_AUDIO_TRACKS,
    MAX_CLIP_SPEED,
    MAX_LETTER_SPACING,
    MAX_STROKE_WIDTH,
    MAX_VIDEO_TRACKS,
    MIN_CLIP_SPEED,
    MIN_LETTER_SPACING,
    BlendMode,
    CalloutStyle,
    CanvasCallout,
    Clip,
    ColorGrade,
    CutoutEffect,
    Project,
    ResolutionPreset,
    SmoothSlowMoMode,
    TextAlign,
    TimelineMarker,
    Track,
    TrackKind,
    Transform,
    TransformKeyframe,
    VideoFx,
    clip_source_span,
    evaluate_callout_local_opacity,
    evaluate_callout_local_transform,
    evaluate_callout_text_color,
    evaluate_clip_opacity,
    evaluate_clip_transform,
    is_clip_active_at_time,
)
from layercut.core.tracking import (
    TrackSample,
    apply_tracked_path_to_callout,
    apply_tracked_path_to_clip,
    simplify_track_keyframes,
    smooth_track_samples,
)

EPSILON = 1e-6
DEFAULT_IMAGE_DURATION = 3.0
MIN_CLIP_DURATION = 1.0 / 60.0
_UNSET = object()


def create_default_project(
    name: str = "Untitled Project",
    resolution: ResolutionPreset = ResolutionPreset.HD_720P,
    fps: int = 30,
) -> Project:
    """Create a new Project with V1-V4 video tracks (bottom-to-top) and A1-A2 audio tracks."""
    tracks = [
        Track(name=f"V{i}", kind=TrackKind.VIDEO)
        for i in range(1, MAX_VIDEO_TRACKS + 1)
    ] + [
        Track(name=f"A{i}", kind=TrackKind.AUDIO)
        for i in range(1, MAX_AUDIO_TRACKS + 1)
    ]
    return Project(name=name, resolution=resolution, fps=fps, tracks=tracks)


def ensure_standard_tracks(project: Project) -> Project:
    """Ensure the project has standard V1-V4 and A1-A2 tracks while keeping existing order."""
    video_tracks = [t for t in project.tracks if t.kind is TrackKind.VIDEO]
    audio_tracks = [t for t in project.tracks if t.kind is TrackKind.AUDIO]

    existing_video_names = {t.name for t in video_tracks}
    for i in range(1, MAX_VIDEO_TRACKS + 1):
        if len(video_tracks) >= MAX_VIDEO_TRACKS:
            break
        candidate = f"V{i}"
        if candidate not in existing_video_names:
            video_tracks.append(Track(name=candidate, kind=TrackKind.VIDEO))
            existing_video_names.add(candidate)

    existing_audio_names = {t.name for t in audio_tracks}
    for i in range(1, MAX_AUDIO_TRACKS + 1):
        if len(audio_tracks) >= MAX_AUDIO_TRACKS:
            break
        candidate = f"A{i}"
        if candidate not in existing_audio_names:
            audio_tracks.append(Track(name=candidate, kind=TrackKind.AUDIO))
            existing_audio_names.add(candidate)

    project.tracks = video_tracks + audio_tracks
    return project


def find_track(project: Project, track_id: str) -> Track | None:
    """Return the Track with the given id, or None."""
    for track in project.tracks:
        if track.id == track_id:
            return track
    return None


def find_clip_and_track(project: Project, clip_id: str) -> tuple[Track, Clip] | None:
    """Return (track, clip) for the given clip id, or None."""
    for track in project.tracks:
        for clip in track.clips:
            if clip.id == clip_id:
                return track, clip
    return None


def is_media_compatible_with_track(media: MediaInfo, track: Track) -> bool:
    """Return True if a media asset can be placed on the given track kind."""
    if track.kind is TrackKind.VIDEO:
        return media.has_video
    return media.has_audio


def has_track_overlap(
    track: Track,
    start: float,
    duration: float,
    *,
    exclude_clip_id: str | None = None,
) -> bool:
    """Return True if [start, start + duration) overlaps any other clip or precedes 0.0."""
    if start < -EPSILON or duration <= 0.0:
        return True
    end = start + duration
    for clip in track.clips:
        if exclude_clip_id is not None and clip.id == exclude_clip_id:
            continue
        if start < clip.timeline_end - EPSILON and clip.timeline_start < end - EPSILON:
            return True
    return False


def clamp_clip_move(
    track: Track,
    desired_start: float,
    duration: float,
    *,
    exclude_clip_id: str | None = None,
) -> float | None:
    """Return a non-overlapping start time near desired_start, or None if no valid slot fits."""
    desired = max(0.0, float(desired_start))
    if not has_track_overlap(track, desired, duration, exclude_clip_id=exclude_clip_id):
        return desired

    others = [
        c for c in track.clips if exclude_clip_id is None or c.id != exclude_clip_id
    ]
    candidates: list[float] = [0.0]
    for other in others:
        candidates.append(other.timeline_end)
        candidates.append(other.timeline_start - duration)

    valid = [
        max(0.0, cand)
        for cand in candidates
        if cand >= -EPSILON
        and not has_track_overlap(
            track, max(0.0, cand), duration, exclude_clip_id=exclude_clip_id
        )
    ]
    if not valid:
        return None
    return min(valid, key=lambda c: abs(c - desired))


def add_clip_to_track(
    project: Project,
    track_id: str,
    media: MediaInfo,
    desired_start: float = 0.0,
    *,
    default_image_duration: float = DEFAULT_IMAGE_DURATION,
) -> Clip | None:
    """Create and insert a Clip for media onto track_id without creating overlaps."""
    track = find_track(project, track_id)
    if track is None or not is_media_compatible_with_track(media, track):
        return None

    duration = (
        float(default_image_duration)
        if media.is_image
        else max(MIN_CLIP_DURATION, float(media.duration))
    )
    start = clamp_clip_move(track, desired_start, duration)
    if start is None:
        start = max((c.timeline_end for c in track.clips), default=0.0)

    has_audio = bool(media.has_audio and not media.is_image)
    clip = Clip(
        source_path=str(Path(media.path)),
        timeline_start=start,
        duration=duration,
        source_in=0.0,
        has_audio=has_audio,
    )
    track.clips.append(clip)
    track.clips.sort(key=lambda c: (c.timeline_start, c.id))
    return clip


def move_clip(
    project: Project,
    clip_id: str,
    target_track_id: str,
    desired_start: float,
) -> bool:
    """Move a clip horizontally and/or across compatible same-kind tracks without overlaps."""
    found = find_clip_and_track(project, clip_id)
    dst_track = find_track(project, target_track_id)
    if found is None or dst_track is None:
        return False

    src_track, clip = found
    if src_track.kind is not dst_track.kind:
        return False

    clamped = clamp_clip_move(
        dst_track,
        desired_start,
        clip.duration,
        exclude_clip_id=clip.id,
    )
    if clamped is None:
        return False

    if src_track.id != dst_track.id:
        src_track.clips = [c for c in src_track.clips if c.id != clip.id]
        dst_track.clips.append(clip)

    clip.timeline_start = clamped
    dst_track.clips.sort(key=lambda c: (c.timeline_start, c.id))
    return True


def trim_clip_left(
    project: Project,
    clip_id: str,
    desired_start: float,
    *,
    max_source_duration: float | None = None,
    is_image: bool = False,
    min_duration: float = 1.0 / 30.0,
) -> bool:
    """Trim a clip's left edge, updating timeline_start, duration, and source_in."""
    found = find_clip_and_track(project, clip_id)
    if found is None:
        return False

    track, clip = found
    old_end = clip.timeline_end
    left_bound = max(
        (
            c.timeline_end
            for c in track.clips
            if c.id != clip.id and c.timeline_end <= clip.timeline_start + EPSILON
        ),
        default=0.0,
    )
    speed = 1.0 if is_image else clip.speed
    if is_image:
        source_bound = 0.0
    elif clip.reversed:
        if max_source_duration is None or max_source_duration <= 0.0:
            source_bound = 0.0
        else:
            max_span = max(min_duration * speed, float(max_source_duration) - clip.source_in)
            source_bound = old_end - (max_span / speed)
    else:
        source_bound = clip.timeline_start - (clip.source_in / speed)

    min_start = max(0.0, left_bound, source_bound)
    max_start = old_end - min_duration
    if min_start > max_start + EPSILON:
        return False

    new_start = min(max(float(desired_start), min_start), max_start)
    delta = new_start - clip.timeline_start
    new_duration = max(min_duration, old_end - new_start)

    if clip.keyframes:
        clip.keyframes = _trim_keyframes_left(
            clip.keyframes,
            clip.timeline_start,
            new_start,
            new_duration,
            evaluate_clip_transform,
            evaluate_clip_opacity,
            clip,
        )

    clip.timeline_start = new_start
    clip.duration = new_duration
    if is_image:
        clip.source_in = 0.0
    elif not clip.reversed:
        clip.source_in = max(0.0, clip.source_in + delta * speed)
    return True


def trim_clip_right(
    project: Project,
    clip_id: str,
    desired_end: float,
    *,
    max_source_duration: float | None = None,
    is_image: bool = False,
    min_duration: float = 1.0 / 30.0,
) -> bool:
    """Trim a clip's right edge while respecting neighbors and source media duration."""
    found = find_clip_and_track(project, clip_id)
    if found is None:
        return False

    track, clip = found
    right_bound = min(
        (
            c.timeline_start
            for c in track.clips
            if c.id != clip.id and c.timeline_start >= clip.timeline_end - EPSILON
        ),
        default=float("inf"),
    )
    speed = 1.0 if is_image else clip.speed
    old_source_end = clip.source_in + clip.duration * speed
    if is_image:
        source_max_end = float("inf")
    elif clip.reversed:
        max_dur = max(min_duration, old_source_end / speed)
        source_max_end = clip.timeline_start + max_dur
    elif max_source_duration is None or max_source_duration <= 0.0:
        source_max_end = float("inf")
    else:
        available_from_in = max(
            min_duration,
            (float(max_source_duration) - clip.source_in) / speed,
        )
        source_max_end = clip.timeline_start + available_from_in

    min_end = clip.timeline_start + min_duration
    max_end = min(right_bound, source_max_end)
    if max_end < min_end - EPSILON:
        return False

    new_end = min(max(float(desired_end), min_end), max_end)
    new_duration = max(min_duration, new_end - clip.timeline_start)

    if clip.keyframes and new_duration < clip.duration - EPSILON:
        clip.keyframes = _trim_keyframes_right(
            clip.keyframes,
            clip.timeline_start,
            new_duration,
            evaluate_clip_transform,
            evaluate_clip_opacity,
            clip,
        )

    clip.duration = new_duration
    if not is_image and clip.reversed:
        clip.source_in = max(0.0, old_source_end - new_duration * speed)
    return True


def split_clip_at_playhead(
    project: Project,
    clip_id: str,
    playhead_sec: float,
    *,
    is_image: bool = False,
    min_duration: float = 1.0 / 30.0,
) -> tuple[Clip, Clip] | None:
    """Split clip_id at playhead_sec into two contiguous clips preserving properties."""
    found = find_clip_and_track(project, clip_id)
    if found is None:
        return None

    track, clip = found
    cut = float(playhead_sec)
    if not (clip.timeline_start + min_duration <= cut <= clip.timeline_end - min_duration):
        return None

    left_duration = cut - clip.timeline_start
    right_duration = clip.timeline_end - cut
    speed = 1.0 if is_image else clip.speed
    if is_image:
        left_source_in = 0.0
        right_source_in = 0.0
    elif clip.reversed:
        right_source_in = clip.source_in
        left_source_in = clip.source_in + right_duration * speed
    else:
        left_source_in = clip.source_in
        right_source_in = clip.source_in + left_duration * speed

    cut_tf = evaluate_clip_transform(clip, cut)
    cut_op = evaluate_clip_opacity(clip, cut)
    orig_kfs = list(clip.keyframes)
    left_kfs: list[TransformKeyframe] = []
    right_kfs: list[TransformKeyframe] = []

    if orig_kfs:
        interpolates_across_cut = (
            orig_kfs[0].time_offset < left_duration - EPSILON
            and orig_kfs[-1].time_offset > left_duration + EPSILON
        )
        left_kfs = [
            TransformKeyframe(
                time_offset=min(left_duration, kf.time_offset),
                offset_x=kf.offset_x,
                offset_y=kf.offset_y,
                scale=kf.scale,
                opacity=kf.opacity,
                rotation_deg=kf.rotation_deg,
                text_color=kf.text_color,
            )
            for kf in orig_kfs
            if kf.time_offset <= left_duration + EPSILON
        ]
        right_kfs = [
            TransformKeyframe(
                time_offset=min(right_duration, max(0.0, kf.time_offset - left_duration)),
                offset_x=kf.offset_x,
                offset_y=kf.offset_y,
                scale=kf.scale,
                opacity=kf.opacity,
                rotation_deg=kf.rotation_deg,
                text_color=kf.text_color,
            )
            for kf in orig_kfs
            if kf.time_offset >= left_duration - EPSILON
        ]
        if interpolates_across_cut:
            if not any(abs(kf.time_offset - left_duration) <= EPSILON for kf in left_kfs):
                left_kfs.append(
                    TransformKeyframe(
                        time_offset=left_duration,
                        offset_x=cut_tf.offset_x,
                        offset_y=cut_tf.offset_y,
                        scale=cut_tf.scale,
                        opacity=cut_op,
                        rotation_deg=cut_tf.rotation_deg,
                    )
                )
            if not any(kf.time_offset <= EPSILON for kf in right_kfs):
                right_kfs.insert(
                    0,
                    TransformKeyframe(
                        time_offset=0.0,
                        offset_x=cut_tf.offset_x,
                        offset_y=cut_tf.offset_y,
                        scale=cut_tf.scale,
                        opacity=cut_op,
                        rotation_deg=cut_tf.rotation_deg,
                    ),
                )
        left_kfs.sort(key=lambda k: k.time_offset)
        right_kfs.sort(key=lambda k: k.time_offset)
        if not left_kfs:
            clip.transform = Transform(
                scale=cut_tf.scale,
                offset_x=cut_tf.offset_x,
                offset_y=cut_tf.offset_y,
                rotation_deg=cut_tf.rotation_deg,
            )
            clip.opacity = cut_op
        right_transform = Transform(
            scale=cut_tf.scale,
            offset_x=cut_tf.offset_x,
            offset_y=cut_tf.offset_y,
            rotation_deg=cut_tf.rotation_deg,
        )
        right_opacity = cut_op
    else:
        right_transform = Transform(
            scale=clip.transform.scale,
            offset_x=clip.transform.offset_x,
            offset_y=clip.transform.offset_y,
            rotation_deg=clip.transform.rotation_deg,
        )
        right_opacity = clip.opacity

    clip.duration = left_duration
    clip.source_in = left_source_in
    clip.keyframes = left_kfs
    right_clip = Clip(
        source_path=clip.source_path,
        timeline_start=cut,
        duration=right_duration,
        source_in=right_source_in,
        opacity=right_opacity,
        blend_mode=clip.blend_mode,
        transform=right_transform,
        has_audio=clip.has_audio,
        volume=clip.volume,
        muted=clip.muted,
        keyframes=right_kfs,
        cutout=CutoutEffect.from_dict(clip.cutout.to_dict()),
        color_grade=ColorGrade.from_dict(clip.color_grade.to_dict()),
        video_fx=VideoFx.from_dict(clip.video_fx.to_dict()),
        speed=clip.speed,
        reversed=clip.reversed,
        smooth_slow_mo=clip.smooth_slow_mo,
        preserve_pitch=clip.preserve_pitch,
    )
    track.clips.append(right_clip)
    track.clips.sort(key=lambda c: (c.timeline_start, c.id))
    return clip, right_clip


def delete_clip(project: Project, clip_id: str) -> bool:
    """Remove clip_id from its track and detach any attached callouts; return True if deleted."""
    for track in project.tracks:
        before = len(track.clips)
        track.clips = [c for c in track.clips if c.id != clip_id]
        if len(track.clips) < before:
            for callout in project.callouts:
                if callout.attached_clip_id == clip_id:
                    callout.attached_clip_id = None
            return True
    return False


def find_marker(project: Project, marker_id: str) -> TimelineMarker | None:
    """Return the TimelineMarker with marker_id, or None."""
    for marker in project.markers:
        if marker.id == marker_id:
            return marker
    return None


def add_marker(
    project: Project,
    time_sec: float,
    label: str = "",
    color: str = "#f59e0b",
    *,
    kind: str = "manual",
) -> TimelineMarker:
    """Create and insert a TimelineMarker sorted by timestamp."""
    marker = TimelineMarker(
        time_sec=max(0.0, float(time_sec)),
        label=label,
        color=color,
        kind=kind,
    )
    project.markers.append(marker)
    project.markers.sort(key=lambda m: (m.time_sec, m.id))
    return marker


def replace_beat_markers(
    project: Project,
    times_sec: Sequence[float],
    *,
    color: str = "#ec4899",
    label_prefix: str = "Beat",
) -> list[TimelineMarker]:
    """Replace all beat markers on project while preserving user manual markers."""
    kept = [m for m in project.markers if m.kind != "beat"]
    sorted_times = sorted(max(0.0, float(t)) for t in times_sec)
    deduped: list[float] = []
    for t in sorted_times:
        if not deduped or abs(t - deduped[-1]) > 1e-4:
            deduped.append(t)

    created = [
        TimelineMarker(
            time_sec=t,
            label=(f"{label_prefix} {idx}" if label_prefix else ""),
            color=color,
            kind="beat",
        )
        for idx, t in enumerate(deduped, start=1)
    ]
    project.markers = kept + created
    project.markers.sort(key=lambda m: (m.time_sec, m.id))
    return created


def clear_beat_markers(project: Project) -> int:
    """Remove all beat markers from project while keeping manual markers intact."""
    before = len(project.markers)
    project.markers = [m for m in project.markers if m.kind != "beat"]
    return before - len(project.markers)


def update_marker(
    project: Project,
    marker_id: str,
    *,
    label: str | None = None,
    color: str | None = None,
) -> bool:
    """Update a marker's label and/or color; return True if found."""
    marker = find_marker(project, marker_id)
    if marker is None:
        return False
    if label is not None:
        marker.label = str(label)
    if color is not None and str(color):
        marker.color = str(color)
    return True


def move_marker(project: Project, marker_id: str, desired_time_sec: float) -> bool:
    """Reposition a marker to desired_time_sec >= 0.0 and keep markers sorted."""
    marker = find_marker(project, marker_id)
    if marker is None:
        return False
    marker.time_sec = max(0.0, float(desired_time_sec))
    project.markers.sort(key=lambda m: (m.time_sec, m.id))
    return True


def delete_marker(project: Project, marker_id: str) -> bool:
    """Delete marker_id from project.markers; return True if removed."""
    before = len(project.markers)
    project.markers = [m for m in project.markers if m.id != marker_id]
    return len(project.markers) < before


def find_adjacent_marker(
    markers: Sequence[TimelineMarker],
    playhead_sec: float,
    direction: int | str,
) -> TimelineMarker | None:
    """Find the nearest marker strictly before (direction < 0) or after (direction > 0) playhead_sec."""
    if isinstance(direction, str):
        norm = direction.strip().lower()
        step = -1 if norm in ("prev", "previous", "left", "-") else 1
    else:
        step = -1 if int(direction) < 0 else 1

    t = float(playhead_sec)
    ordered = sorted(markers, key=lambda m: (m.time_sec, m.id))
    if step < 0:
        for marker in reversed(ordered):
            if marker.time_sec < t - EPSILON:
                return marker
        return None
    for marker in ordered:
        if marker.time_sec > t + EPSILON:
            return marker
    return None


def find_clip_keyframe_at(
    clip: Clip,
    timeline_time: float,
    *,
    tolerance_sec: float = 0.02,
) -> TransformKeyframe | None:
    """Return the clip keyframe closest to timeline_time within tolerance_sec, or None."""
    t = float(timeline_time)
    if t < clip.timeline_start - tolerance_sec or t > clip.timeline_end + tolerance_sec:
        return None
    local_t = t - clip.timeline_start
    best: TransformKeyframe | None = None
    best_dist = float("inf")
    for kf in clip.keyframes:
        dist = abs(kf.time_offset - local_t)
        if dist <= tolerance_sec and dist < best_dist:
            best_dist = dist
            best = kf
    return best


def upsert_clip_keyframe(
    clip: Clip,
    timeline_time: float,
    transform: Transform | None = None,
    *,
    opacity: float | None = None,
    tolerance_sec: float = 1e-3,
) -> TransformKeyframe:
    """Insert or update an animation pin at timeline_time clamped to [0, clip.duration]."""
    tf = (
        Transform(
            scale=transform.scale,
            offset_x=transform.offset_x,
            offset_y=transform.offset_y,
            rotation_deg=transform.rotation_deg,
        )
        if transform is not None
        else evaluate_clip_transform(clip, timeline_time)
    )
    op = (
        min(1.0, max(0.0, float(opacity)))
        if opacity is not None
        else evaluate_clip_opacity(clip, timeline_time)
    )
    local_t = min(clip.duration, max(0.0, float(timeline_time) - clip.timeline_start))
    clip.transform = Transform(
        scale=tf.scale,
        offset_x=tf.offset_x,
        offset_y=tf.offset_y,
        rotation_deg=tf.rotation_deg,
    )
    clip.opacity = op

    existing = find_clip_keyframe_at(
        clip,
        clip.timeline_start + local_t,
        tolerance_sec=max(0.0, float(tolerance_sec)),
    )
    if existing is not None:
        existing.scale = tf.scale
        existing.offset_x = tf.offset_x
        existing.offset_y = tf.offset_y
        existing.rotation_deg = tf.rotation_deg
        existing.opacity = op
        return existing

    created = TransformKeyframe(
        time_offset=local_t,
        offset_x=tf.offset_x,
        offset_y=tf.offset_y,
        scale=tf.scale,
        opacity=op,
        rotation_deg=tf.rotation_deg,
    )
    clip.keyframes.append(created)
    clip.keyframes.sort(key=lambda k: k.time_offset)
    return created


def remove_clip_keyframe_at(
    clip: Clip,
    timeline_time: float,
    *,
    tolerance_sec: float = 0.02,
) -> bool:
    """Remove the keyframe near timeline_time while preserving evaluated state if emptied."""
    target = find_clip_keyframe_at(clip, timeline_time, tolerance_sec=tolerance_sec)
    if target is None:
        return False
    current_tf = evaluate_clip_transform(clip, timeline_time)
    current_op = evaluate_clip_opacity(clip, timeline_time)
    clip.keyframes = [kf for kf in clip.keyframes if kf is not target]
    if not clip.keyframes:
        clip.transform = current_tf
        clip.opacity = current_op
    return True


def find_adjacent_keyframe_time(
    clip: Clip,
    timeline_time: float,
    direction: int,
) -> float | None:
    """Return the timeline timestamp of the adjacent keyframe before or after timeline_time."""
    if not clip.keyframes:
        return None
    t = float(timeline_time)
    times = [clip.timeline_start + kf.time_offset for kf in clip.keyframes]
    if direction < 0:
        for kt in reversed(times):
            if kt < t - 1e-4:
                return kt
        return None
    for kt in times:
        if kt > t + 1e-4:
            return kt
    return None


def compute_fill_frame_scale(
    src_w: int,
    src_h: int,
    canvas_w: int,
    canvas_h: int,
) -> float:
    """Return exact Transform.scale needed for a source frame to cover/fill (canvas_w, canvas_h)."""
    safe_src_w = max(1, int(src_w))
    safe_src_h = max(1, int(src_h))
    safe_canvas_w = max(1, int(canvas_w))
    safe_canvas_h = max(1, int(canvas_h))
    fit = min(safe_canvas_w / float(safe_src_w), safe_canvas_h / float(safe_src_h))
    fitted_w = safe_src_w * fit
    fitted_h = safe_src_h * fit
    return max(safe_canvas_w / fitted_w, safe_canvas_h / fitted_h)


def find_callout(project: Project, callout_id: str) -> CanvasCallout | None:
    """Return the CanvasCallout with callout_id, or None."""
    for callout in project.callouts:
        if callout.id == callout_id:
            return callout
    return None


def add_callout(
    project: Project,
    *,
    text: str = "Pin Label",
    timeline_start: float = 0.0,
    duration: float = 3.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    scale: float = 1.0,
    opacity: float = 1.0,
    blend_mode: BlendMode = BlendMode.NORMAL,
    style: CalloutStyle = CalloutStyle.PIN_BADGE,
    color: str = "#f59e0b",
    text_color: str = "#ffffff",
    font_size: int = 28,
    attached_clip_id: str | None = None,
    font_family: str = DEFAULT_FONT_FAMILY,
    bold: bool = True,
    italic: bool = False,
    align: TextAlign = TextAlign.CENTER,
    stroke_color: str = "#000000",
    stroke_width: int = 0,
    shadow_enabled: bool = True,
    bg_opacity: float = 0.72,
    letter_spacing: float = 0.0,
    rotation_deg: float = 0.0,
) -> CanvasCallout:
    """Create and append a CanvasCallout to project.callouts."""
    callout = CanvasCallout(
        text=text,
        timeline_start=max(0.0, float(timeline_start)),
        duration=float(duration),
        offset_x=float(offset_x),
        offset_y=float(offset_y),
        scale=float(scale),
        opacity=float(opacity),
        blend_mode=BlendMode(blend_mode),
        style=CalloutStyle(style),
        color=color,
        text_color=text_color,
        font_size=int(font_size),
        attached_clip_id=attached_clip_id,
        font_family=font_family,
        bold=bold,
        italic=italic,
        align=TextAlign(align),
        stroke_color=stroke_color,
        stroke_width=int(stroke_width),
        shadow_enabled=shadow_enabled,
        bg_opacity=float(bg_opacity),
        letter_spacing=float(letter_spacing),
        rotation_deg=float(rotation_deg),
    )
    project.callouts.append(callout)
    return callout


class TextPreset(StrEnum):
    """Curated one-click style presets for on-video text & callout overlays."""

    VIRAL_BOLD = "viral_bold"
    NEON_TITLE = "neon_title"
    SUBTITLE_BAR = "subtitle_bar"
    MINIMALIST = "minimalist"
    PIN_BADGE = "pin_badge"


TEXT_PRESETS: dict[TextPreset, dict[str, Any]] = {
    TextPreset.VIRAL_BOLD: {
        "style": CalloutStyle.TEXT_OUTLINE,
        "font_family": "Impact",
        "bold": True,
        "italic": False,
        "text_color": "#ffffff",
        "stroke_color": "#000000",
        "stroke_width": 6,
        "shadow_enabled": True,
        "letter_spacing": 1.0,
    },
    TextPreset.NEON_TITLE: {
        "style": CalloutStyle.TEXT_NEON,
        "font_family": "Bahnschrift",
        "bold": True,
        "italic": False,
        "text_color": "#ffffff",
        "color": "#22d3ee",
        "stroke_width": 0,
        "shadow_enabled": False,
        "letter_spacing": 2.0,
    },
    TextPreset.SUBTITLE_BAR: {
        "style": CalloutStyle.TEXT_BOX,
        "font_family": "Segoe UI",
        "bold": True,
        "italic": False,
        "text_color": "#ffffff",
        "color": "#000000",
        "stroke_width": 0,
        "shadow_enabled": False,
        "bg_opacity": 0.68,
        "letter_spacing": 0.0,
    },
    TextPreset.MINIMALIST: {
        "style": CalloutStyle.TEXT_CLEAN,
        "font_family": "Segoe UI",
        "bold": False,
        "italic": False,
        "text_color": "#ffffff",
        "stroke_width": 0,
        "shadow_enabled": True,
        "letter_spacing": 0.5,
    },
    TextPreset.PIN_BADGE: {
        "style": CalloutStyle.PIN_BADGE,
        "font_family": "Segoe UI",
        "bold": True,
        "italic": False,
        "color": "#f59e0b",
        "text_color": "#ffffff",
        "stroke_width": 0,
        "shadow_enabled": True,
        "letter_spacing": 0.0,
    },
}


def apply_callout_text_preset(callout: CanvasCallout, preset: TextPreset | str) -> None:
    """Apply a curated typography & style preset to callout in place."""
    resolved = TextPreset(preset)
    spec = TEXT_PRESETS[resolved]
    callout.style = CalloutStyle(spec["style"])
    callout.font_family = str(spec.get("font_family", DEFAULT_FONT_FAMILY))
    callout.bold = bool(spec.get("bold", True))
    callout.italic = bool(spec.get("italic", False))
    if "color" in spec:
        callout.color = str(spec["color"])
    if "text_color" in spec:
        callout.text_color = str(spec["text_color"])
    if "stroke_color" in spec:
        callout.stroke_color = str(spec["stroke_color"])
    callout.stroke_width = int(spec.get("stroke_width", 0))
    callout.shadow_enabled = bool(spec.get("shadow_enabled", True))
    if "bg_opacity" in spec:
        callout.bg_opacity = min(1.0, max(0.0, float(spec["bg_opacity"])))
    callout.letter_spacing = min(
        MAX_LETTER_SPACING,
        max(MIN_LETTER_SPACING, float(spec.get("letter_spacing", 0.0))),
    )


def _trim_keyframes_left(
    keyframes: list[TransformKeyframe],
    timeline_start: float,
    new_start: float,
    new_duration: float,
    evaluate_tf: Any,
    evaluate_op: Any,
    target: Any,
) -> list[TransformKeyframe]:
    delta = new_start - timeline_start
    boundary_tf = evaluate_tf(target, new_start)
    boundary_op = evaluate_op(target, new_start)
    orig_kfs = list(keyframes)
    has_color_pins = isinstance(target, CanvasCallout) and any(
        kf.text_color is not None for kf in orig_kfs
    )
    boundary_color = evaluate_callout_text_color(target, new_start) if has_color_pins else None
    kept = [
        TransformKeyframe(
            time_offset=min(new_duration, max(0.0, kf.time_offset - delta)),
            offset_x=kf.offset_x,
            offset_y=kf.offset_y,
            scale=kf.scale,
            opacity=kf.opacity,
            rotation_deg=kf.rotation_deg,
            text_color=kf.text_color,
        )
        for kf in orig_kfs
        if -EPSILON <= (kf.time_offset - delta) <= new_duration + EPSILON
    ]
    if (
        delta > EPSILON
        and orig_kfs[0].time_offset < delta - EPSILON
        and orig_kfs[-1].time_offset > delta + EPSILON
        and not any(kf.time_offset <= EPSILON for kf in kept)
    ):
        kept.insert(
            0,
            TransformKeyframe(
                time_offset=0.0,
                offset_x=boundary_tf.offset_x,
                offset_y=boundary_tf.offset_y,
                scale=boundary_tf.scale,
                opacity=boundary_op,
                rotation_deg=boundary_tf.rotation_deg,
                text_color=boundary_color,
            ),
        )
    if not kept:
        if hasattr(target, "transform"):
            target.transform = boundary_tf
        else:
            target.offset_x = boundary_tf.offset_x
            target.offset_y = boundary_tf.offset_y
            target.scale = boundary_tf.scale
            target.rotation_deg = boundary_tf.rotation_deg
            if boundary_color is not None:
                target.text_color = boundary_color
        target.opacity = boundary_op
    kept.sort(key=lambda k: k.time_offset)
    return kept


def _trim_keyframes_right(
    keyframes: list[TransformKeyframe],
    timeline_start: float,
    new_duration: float,
    evaluate_tf: Any,
    evaluate_op: Any,
    target: Any,
) -> list[TransformKeyframe]:
    boundary_tf = evaluate_tf(target, timeline_start + new_duration)
    boundary_op = evaluate_op(target, timeline_start + new_duration)
    orig_kfs = list(keyframes)
    has_color_pins = isinstance(target, CanvasCallout) and any(
        kf.text_color is not None for kf in orig_kfs
    )
    boundary_color = (
        evaluate_callout_text_color(target, timeline_start + new_duration)
        if has_color_pins
        else None
    )
    kept = [
        TransformKeyframe(
            time_offset=min(new_duration, kf.time_offset),
            offset_x=kf.offset_x,
            offset_y=kf.offset_y,
            scale=kf.scale,
            opacity=kf.opacity,
            rotation_deg=kf.rotation_deg,
            text_color=kf.text_color,
        )
        for kf in orig_kfs
        if kf.time_offset <= new_duration + EPSILON
    ]
    if (
        orig_kfs[0].time_offset < new_duration - EPSILON
        and orig_kfs[-1].time_offset > new_duration + EPSILON
        and not any(abs(kf.time_offset - new_duration) <= EPSILON for kf in kept)
    ):
        kept.append(
            TransformKeyframe(
                time_offset=new_duration,
                offset_x=boundary_tf.offset_x,
                offset_y=boundary_tf.offset_y,
                scale=boundary_tf.scale,
                opacity=boundary_op,
                rotation_deg=boundary_tf.rotation_deg,
                text_color=boundary_color,
            )
        )
    if not kept:
        if hasattr(target, "transform"):
            target.transform = boundary_tf
        else:
            target.offset_x = boundary_tf.offset_x
            target.offset_y = boundary_tf.offset_y
            target.scale = boundary_tf.scale
            target.rotation_deg = boundary_tf.rotation_deg
            if boundary_color is not None:
                target.text_color = boundary_color
        target.opacity = boundary_op
    kept.sort(key=lambda k: k.time_offset)
    return kept


def find_callout_keyframe_at(
    callout: CanvasCallout,
    timeline_time: float,
    *,
    tolerance_sec: float = 0.02,
) -> TransformKeyframe | None:
    """Return the callout keyframe closest to timeline_time within tolerance_sec, or None."""
    t = float(timeline_time)
    if t < callout.timeline_start - tolerance_sec or t > callout.timeline_end + tolerance_sec:
        return None
    local_t = t - callout.timeline_start
    best: TransformKeyframe | None = None
    best_dist = float("inf")
    for kf in callout.keyframes:
        dist = abs(kf.time_offset - local_t)
        if dist <= tolerance_sec and dist < best_dist:
            best_dist = dist
            best = kf
    return best


def upsert_callout_keyframe(
    callout: CanvasCallout,
    timeline_time: float,
    transform: Transform | None = None,
    *,
    opacity: float | None = None,
    text_color: str | None = None,
    tolerance_sec: float = 1e-3,
) -> TransformKeyframe:
    """Insert or update a callout animation pin at timeline_time clamped to [0, callout.duration]."""
    tf = (
        Transform(
            scale=transform.scale,
            offset_x=transform.offset_x,
            offset_y=transform.offset_y,
            rotation_deg=transform.rotation_deg,
        )
        if transform is not None
        else evaluate_callout_local_transform(callout, timeline_time)
    )
    op = (
        min(1.0, max(0.0, float(opacity)))
        if opacity is not None
        else evaluate_callout_local_opacity(callout, timeline_time)
    )
    local_t = min(callout.duration, max(0.0, float(timeline_time) - callout.timeline_start))
    existing = find_callout_keyframe_at(
        callout,
        callout.timeline_start + local_t,
        tolerance_sec=max(0.0, float(tolerance_sec)),
    )
    if text_color is not None:
        effective_color = str(text_color)
    elif existing is not None and existing.text_color is not None:
        effective_color = existing.text_color
    else:
        effective_color = evaluate_callout_text_color(callout, timeline_time)

    callout.offset_x = tf.offset_x
    callout.offset_y = tf.offset_y
    callout.scale = tf.scale
    callout.rotation_deg = tf.rotation_deg
    callout.opacity = op
    if text_color is not None:
        callout.text_color = effective_color

    if existing is not None:
        existing.scale = tf.scale
        existing.offset_x = tf.offset_x
        existing.offset_y = tf.offset_y
        existing.rotation_deg = tf.rotation_deg
        existing.opacity = op
        existing.text_color = effective_color
        return existing

    created = TransformKeyframe(
        time_offset=local_t,
        offset_x=tf.offset_x,
        offset_y=tf.offset_y,
        scale=tf.scale,
        opacity=op,
        rotation_deg=tf.rotation_deg,
        text_color=effective_color,
    )
    callout.keyframes.append(created)
    callout.keyframes.sort(key=lambda k: k.time_offset)
    return created


def remove_callout_keyframe_at(
    callout: CanvasCallout,
    timeline_time: float,
    *,
    tolerance_sec: float = 0.02,
) -> bool:
    """Remove the callout keyframe near timeline_time while preserving evaluated state if emptied."""
    target = find_callout_keyframe_at(callout, timeline_time, tolerance_sec=tolerance_sec)
    if target is None:
        return False
    current_tf = evaluate_callout_local_transform(callout, timeline_time)
    current_op = evaluate_callout_local_opacity(callout, timeline_time)
    current_color = evaluate_callout_text_color(callout, timeline_time)
    callout.keyframes = [kf for kf in callout.keyframes if kf is not target]
    if not callout.keyframes:
        callout.offset_x = current_tf.offset_x
        callout.offset_y = current_tf.offset_y
        callout.scale = current_tf.scale
        callout.rotation_deg = current_tf.rotation_deg
        callout.opacity = current_op
        callout.text_color = current_color
    return True


def find_adjacent_callout_keyframe_time(
    callout: CanvasCallout,
    timeline_time: float,
    direction: int,
) -> float | None:
    """Return the timeline timestamp of the adjacent callout keyframe before or after timeline_time."""
    if not callout.keyframes:
        return None
    t = float(timeline_time)
    times = [callout.timeline_start + kf.time_offset for kf in callout.keyframes]
    if direction < 0:
        for kt in reversed(times):
            if kt < t - 1e-4:
                return kt
        return None
    for kt in times:
        if kt > t + 1e-4:
            return kt
    return None


def clear_clip_keyframes(clip: Clip, timeline_time: float) -> bool:
    """Clear all keyframes on clip while preserving its evaluated Transform and opacity."""
    if not clip.keyframes:
        return False
    tf = evaluate_clip_transform(clip, timeline_time)
    op = evaluate_clip_opacity(clip, timeline_time)
    clip.keyframes = []
    clip.transform = tf
    clip.opacity = op
    return True


def clear_callout_keyframes(callout: CanvasCallout, timeline_time: float) -> bool:
    """Clear all keyframes on callout while preserving its evaluated local Transform, opacity, and text color."""
    if not callout.keyframes:
        return False
    tf = evaluate_callout_local_transform(callout, timeline_time)
    op = evaluate_callout_local_opacity(callout, timeline_time)
    color = evaluate_callout_text_color(callout, timeline_time)
    callout.keyframes = []
    callout.offset_x = tf.offset_x
    callout.offset_y = tf.offset_y
    callout.scale = tf.scale
    callout.rotation_deg = tf.rotation_deg
    callout.opacity = op
    callout.text_color = color
    return True


def update_callout(
    project: Project,
    callout_id: str,
    *,
    text: str | None = None,
    timeline_start: float | None = None,
    duration: float | None = None,
    offset_x: float | None = None,
    offset_y: float | None = None,
    scale: float | None = None,
    opacity: float | None = None,
    rotation_deg: float | None = None,
    blend_mode: BlendMode | str | None = None,
    style: CalloutStyle | str | None = None,
    color: str | None = None,
    text_color: str | None = None,
    font_size: int | None = None,
    attached_clip_id: Any = _UNSET,
    font_family: str | None = None,
    bold: bool | None = None,
    italic: bool | None = None,
    align: TextAlign | str | None = None,
    stroke_color: str | None = None,
    stroke_width: int | None = None,
    shadow_enabled: bool | None = None,
    bg_opacity: float | None = None,
    letter_spacing: float | None = None,
) -> bool:
    """Update fields on callout_id in place; return True if found."""
    callout = find_callout(project, callout_id)
    if callout is None:
        return False
    if text is not None:
        callout.text = str(text)
    if timeline_start is not None:
        callout.timeline_start = max(0.0, float(timeline_start))
    if duration is not None:
        new_dur = float(duration)
        if new_dur <= 0.0:
            raise ValueError(f"CanvasCallout.duration must be > 0, got {new_dur}")
        if callout.keyframes and new_dur < callout.duration - EPSILON:
            callout.keyframes = _trim_keyframes_right(
                callout.keyframes,
                callout.timeline_start,
                new_dur,
                evaluate_callout_local_transform,
                evaluate_callout_local_opacity,
                callout,
            )
        callout.duration = new_dur
    if offset_x is not None:
        callout.offset_x = float(offset_x)
    if offset_y is not None:
        callout.offset_y = float(offset_y)
    if scale is not None:
        new_scale = float(scale)
        if new_scale <= 0.0:
            raise ValueError(f"CanvasCallout.scale must be > 0, got {new_scale}")
        callout.scale = new_scale
    if opacity is not None:
        callout.opacity = min(1.0, max(0.0, float(opacity)))
    if rotation_deg is not None:
        callout.rotation_deg = max(-3600.0, min(3600.0, float(rotation_deg)))
    if blend_mode is not None:
        callout.blend_mode = BlendMode(blend_mode)
    if style is not None:
        callout.style = CalloutStyle(style)
    if color is not None and str(color):
        callout.color = str(color)
    if text_color is not None and str(text_color):
        callout.text_color = str(text_color)
    if font_size is not None:
        callout.font_size = min(200, max(8, int(font_size)))
    if attached_clip_id is not _UNSET:
        callout.attached_clip_id = str(attached_clip_id) if attached_clip_id else None
    if font_family is not None:
        cleaned = str(font_family).strip()
        callout.font_family = cleaned or DEFAULT_FONT_FAMILY
    if bold is not None:
        callout.bold = bool(bold)
    if italic is not None:
        callout.italic = bool(italic)
    if align is not None:
        callout.align = TextAlign(align)
    if stroke_color is not None and str(stroke_color).strip():
        callout.stroke_color = str(stroke_color).strip()
    if stroke_width is not None:
        callout.stroke_width = min(MAX_STROKE_WIDTH, max(0, int(stroke_width)))
    if shadow_enabled is not None:
        callout.shadow_enabled = bool(shadow_enabled)
    if bg_opacity is not None:
        callout.bg_opacity = min(1.0, max(0.0, float(bg_opacity)))
    if letter_spacing is not None:
        callout.letter_spacing = min(
            MAX_LETTER_SPACING, max(MIN_LETTER_SPACING, float(letter_spacing))
        )
    return True


def move_callout(project: Project, callout_id: str, desired_start: float) -> bool:
    """Reposition a callout horizontally in time clamped to >= 0.0."""
    callout = find_callout(project, callout_id)
    if callout is None:
        return False
    callout.timeline_start = max(0.0, float(desired_start))
    return True


def trim_callout_left(
    project: Project,
    callout_id: str,
    desired_start: float,
    *,
    min_duration: float = 1.0 / 30.0,
) -> bool:
    """Trim a callout's left edge while preserving keyframe continuity, timeline_end, and min_duration."""
    callout = find_callout(project, callout_id)
    if callout is None:
        return False
    old_end = callout.timeline_end
    max_start = old_end - max(EPSILON, float(min_duration))
    if max_start < -EPSILON:
        return False
    new_start = min(max(0.0, float(desired_start)), max(0.0, max_start))
    new_duration = max(float(min_duration), old_end - new_start)
    if callout.keyframes:
        callout.keyframes = _trim_keyframes_left(
            callout.keyframes,
            callout.timeline_start,
            new_start,
            new_duration,
            evaluate_callout_local_transform,
            evaluate_callout_local_opacity,
            callout,
        )
    callout.timeline_start = new_start
    callout.duration = new_duration
    return True


def trim_callout_right(
    project: Project,
    callout_id: str,
    desired_end: float,
    *,
    min_duration: float = 1.0 / 30.0,
) -> bool:
    """Trim a callout's right edge while preserving keyframe continuity, timeline_start, and min_duration."""
    callout = find_callout(project, callout_id)
    if callout is None:
        return False
    min_dur = max(EPSILON, float(min_duration))
    min_end = callout.timeline_start + min_dur
    new_end = max(min_end, float(desired_end))
    new_duration = max(min_dur, new_end - callout.timeline_start)
    if callout.keyframes and new_duration < callout.duration - EPSILON:
        callout.keyframes = _trim_keyframes_right(
            callout.keyframes,
            callout.timeline_start,
            new_duration,
            evaluate_callout_local_transform,
            evaluate_callout_local_opacity,
            callout,
        )
    callout.duration = new_duration
    return True


def delete_callout(project: Project, callout_id: str) -> bool:
    """Remove callout_id from project.callouts; return True if deleted."""
    before = len(project.callouts)
    project.callouts = [c for c in project.callouts if c.id != callout_id]
    return len(project.callouts) < before


def set_clip_speed(
    project: Project,
    clip_id: str,
    new_speed: float,
    *,
    is_image: bool = False,
    min_duration: float = 1.0 / 30.0,
) -> bool:
    """Update clip playback speed (0.25x..8.0x), retiming duration, keyframes, and non-overlap bounds."""
    found = find_clip_and_track(project, clip_id)
    if found is None or is_image:
        return False

    track, clip = found
    target_speed = min(MAX_CLIP_SPEED, max(MIN_CLIP_SPEED, float(new_speed)))
    old_duration = clip.duration
    span = clip_source_span(clip, is_image=False)
    desired_duration = max(float(min_duration), span / target_speed)

    right_bound = min(
        (
            c.timeline_start
            for c in track.clips
            if c.id != clip.id and c.timeline_start >= clip.timeline_end - EPSILON
        ),
        default=float("inf"),
    )
    if right_bound < float("inf"):
        max_dur = max(float(min_duration), right_bound - clip.timeline_start)
        new_duration = min(desired_duration, max_dur)
    else:
        new_duration = desired_duration

    old_source_end = clip.source_in + span
    if clip.reversed and new_duration < desired_duration - EPSILON:
        clip.source_in = max(0.0, old_source_end - new_duration * target_speed)

    if clip.keyframes and old_duration > EPSILON:
        ratio = new_duration / old_duration
        for kf in clip.keyframes:
            kf.time_offset = min(new_duration, max(0.0, kf.time_offset * ratio))
        clip.keyframes.sort(key=lambda k: k.time_offset)

    clip.speed = target_speed
    clip.duration = new_duration
    return True


def set_clip_reversed(
    project: Project,
    clip_id: str,
    reversed_flag: bool,
    *,
    is_image: bool = False,
) -> bool:
    """Toggle reverse playback on a non-image clip without altering timeline placement."""
    found = find_clip_and_track(project, clip_id)
    if found is None or is_image:
        return False
    _, clip = found
    clip.reversed = bool(reversed_flag)
    return True


def clone_clip(
    clip: Clip,
    *,
    timeline_start: float | None = None,
    new_id: str | None = None,
) -> Clip:
    """Return a deep-cloned Clip with a fresh id and optional new timeline_start."""
    data = clip.to_dict()
    data["id"] = str(new_id) if new_id else uuid.uuid4().hex
    if timeline_start is not None:
        data["timeline_start"] = max(0.0, float(timeline_start))
    return Clip.from_dict(data)


def clone_callout(
    callout: CanvasCallout,
    *,
    timeline_start: float | None = None,
    attached_clip_id: Any = _UNSET,
    new_id: str | None = None,
) -> CanvasCallout:
    """Return a deep-cloned CanvasCallout with a fresh id and optional placement override."""
    data = callout.to_dict()
    data["id"] = str(new_id) if new_id else uuid.uuid4().hex
    if timeline_start is not None:
        data["timeline_start"] = max(0.0, float(timeline_start))
    if attached_clip_id is not _UNSET:
        data["attached_clip_id"] = str(attached_clip_id) if attached_clip_id else None
    return CanvasCallout.from_dict(data)


def _find_non_overlapping_start(
    track: Track,
    desired_start: float,
    duration: float,
) -> float:
    """Find earliest start >= max(0.0, desired_start) on track without overlapping existing clips."""
    candidate = max(0.0, float(desired_start))
    for existing in sorted(track.clips, key=lambda c: (c.timeline_start, c.timeline_end)):
        if existing.timeline_end <= candidate + EPSILON:
            continue
        if candidate + duration <= existing.timeline_start + EPSILON:
            break
        candidate = max(candidate, existing.timeline_end)
    return candidate


def paste_clip_to_track(
    project: Project,
    target_track_index: int,
    template: Clip,
    desired_start: float,
) -> Clip | None:
    """Clone template and insert onto target_track_index at the earliest non-overlapping start >= desired_start."""
    if not (0 <= target_track_index < len(project.tracks)):
        return None
    track = project.tracks[target_track_index]
    start = _find_non_overlapping_start(track, desired_start, template.duration)
    pasted = clone_clip(template, timeline_start=start)
    track.clips.append(pasted)
    track.clips.sort(key=lambda c: (c.timeline_start, c.id))
    return pasted


def duplicate_clip(project: Project, clip_id: str) -> Clip | None:
    """Duplicate clip_id immediately after its timeline_end on the same track."""
    found = find_clip_and_track(project, clip_id)
    if found is None:
        return None
    track, clip = found
    target_idx = project.tracks.index(track)
    return paste_clip_to_track(project, target_idx, clip, clip.timeline_end)


def duplicate_callout(
    project: Project,
    callout_id: str,
    *,
    desired_start: float | None = None,
) -> CanvasCallout | None:
    """Duplicate callout_id (unattached) at desired_start or immediately after its timeline_end."""
    callout = find_callout(project, callout_id)
    if callout is None:
        return None
    start = callout.timeline_end if desired_start is None else max(0.0, float(desired_start))
    cloned = clone_callout(callout, timeline_start=start, attached_clip_id=None)
    project.callouts.append(cloned)
    project.callouts.sort(key=lambda c: (c.timeline_start, c.id))
    return cloned


def copy_track_clips(project: Project, track_index: int) -> list[Clip]:
    """Return deep-copied snapshots of all clips on track_index sorted by timeline_start."""
    if not (0 <= track_index < len(project.tracks)):
        return []
    track = project.tracks[track_index]
    return [
        clone_clip(clip)
        for clip in sorted(track.clips, key=lambda c: (c.timeline_start, c.id))
    ]


def paste_track_clips(
    project: Project,
    target_track_index: int,
    templates: Sequence[Clip],
    *,
    start_offset: float | None = None,
) -> list[Clip]:
    """Paste copied track clips onto target_track_index, shifting relative to start_offset if provided."""
    if not (0 <= target_track_index < len(project.tracks)) or not templates:
        return []
    ordered = sorted(templates, key=lambda c: (c.timeline_start, c.id))
    min_start = ordered[0].timeline_start
    pasted_list: list[Clip] = []
    for tmpl in ordered:
        if start_offset is not None:
            desired = max(0.0, float(start_offset) + (tmpl.timeline_start - min_start))
        else:
            desired = max(0.0, tmpl.timeline_start)
        pasted = paste_clip_to_track(project, target_track_index, tmpl, desired)
        if pasted is not None:
            pasted_list.append(pasted)
    return pasted_list


def find_next_free_track(
    project: Project,
    kind: TrackKind,
    *,
    after_index: int | None = None,
) -> int:
    """Return index of an empty Track of matching kind (preferring after_index), or -1 if none."""
    empty_indices = [
        idx
        for idx, tr in enumerate(project.tracks)
        if tr.kind is kind and not tr.clips
    ]
    if not empty_indices:
        return -1
    if after_index is not None:
        after = [idx for idx in empty_indices if idx > after_index]
        if after:
            return after[0]
    return empty_indices[0]


def duplicate_track_to_next_free(
    project: Project,
    source_track_index: int,
) -> tuple[int, list[Clip]] | None:
    """Copy all clips from source_track_index to the next empty track of matching kind."""
    if not (0 <= source_track_index < len(project.tracks)):
        return None
    src_track = project.tracks[source_track_index]
    target_idx = find_next_free_track(
        project,
        src_track.kind,
        after_index=source_track_index,
    )
    if target_idx < 0:
        return None
    templates = copy_track_clips(project, source_track_index)
    pasted = paste_track_clips(project, target_idx, templates, start_offset=None)
    return target_idx, pasted
