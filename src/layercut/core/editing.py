"""Pure-Python timeline editing operations, overlap prevention, and track helpers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from layercut.core.media_probe import MediaInfo
from layercut.core.models import (
    MAX_AUDIO_TRACKS,
    MAX_VIDEO_TRACKS,
    BlendMode,
    CalloutStyle,
    CanvasCallout,
    Clip,
    ColorGrade,
    CutoutEffect,
    Project,
    ResolutionPreset,
    TimelineMarker,
    Track,
    TrackKind,
    Transform,
    TransformKeyframe,
    VideoFx,
    evaluate_callout_local_opacity,
    evaluate_callout_local_transform,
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
    source_bound = 0.0 if is_image else (clip.timeline_start - clip.source_in)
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
    clip.source_in = 0.0 if is_image else max(0.0, clip.source_in + delta)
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
    if is_image or max_source_duration is None or max_source_duration <= 0.0:
        source_max_end = float("inf")
    else:
        available_from_in = max(min_duration, float(max_source_duration) - clip.source_in)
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
    right_source_in = 0.0 if is_image else (clip.source_in + left_duration)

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
                    ),
                )
        left_kfs.sort(key=lambda k: k.time_offset)
        right_kfs.sort(key=lambda k: k.time_offset)
        if not left_kfs:
            clip.transform = Transform(
                scale=cut_tf.scale,
                offset_x=cut_tf.offset_x,
                offset_y=cut_tf.offset_y,
            )
            clip.opacity = cut_op
        right_transform = Transform(
            scale=cut_tf.scale,
            offset_x=cut_tf.offset_x,
            offset_y=cut_tf.offset_y,
        )
        right_opacity = cut_op
    else:
        right_transform = Transform(
            scale=clip.transform.scale,
            offset_x=clip.transform.offset_x,
            offset_y=clip.transform.offset_y,
        )
        right_opacity = clip.opacity

    clip.duration = left_duration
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
        Transform(scale=transform.scale, offset_x=transform.offset_x, offset_y=transform.offset_y)
        if transform is not None
        else evaluate_clip_transform(clip, timeline_time)
    )
    op = (
        min(1.0, max(0.0, float(opacity)))
        if opacity is not None
        else evaluate_clip_opacity(clip, timeline_time)
    )
    local_t = min(clip.duration, max(0.0, float(timeline_time) - clip.timeline_start))
    clip.transform = Transform(scale=tf.scale, offset_x=tf.offset_x, offset_y=tf.offset_y)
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
        existing.opacity = op
        return existing

    created = TransformKeyframe(
        time_offset=local_t,
        offset_x=tf.offset_x,
        offset_y=tf.offset_y,
        scale=tf.scale,
        opacity=op,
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
    )
    project.callouts.append(callout)
    return callout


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
    kept = [
        TransformKeyframe(
            time_offset=min(new_duration, max(0.0, kf.time_offset - delta)),
            offset_x=kf.offset_x,
            offset_y=kf.offset_y,
            scale=kf.scale,
            opacity=kf.opacity,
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
            ),
        )
    if not kept:
        if hasattr(target, "transform"):
            target.transform = boundary_tf
        else:
            target.offset_x = boundary_tf.offset_x
            target.offset_y = boundary_tf.offset_y
            target.scale = boundary_tf.scale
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
    kept = [
        TransformKeyframe(
            time_offset=min(new_duration, kf.time_offset),
            offset_x=kf.offset_x,
            offset_y=kf.offset_y,
            scale=kf.scale,
            opacity=kf.opacity,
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
            )
        )
    if not kept:
        if hasattr(target, "transform"):
            target.transform = boundary_tf
        else:
            target.offset_x = boundary_tf.offset_x
            target.offset_y = boundary_tf.offset_y
            target.scale = boundary_tf.scale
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
    tolerance_sec: float = 1e-3,
) -> TransformKeyframe:
    """Insert or update a callout animation pin at timeline_time clamped to [0, callout.duration]."""
    tf = (
        Transform(scale=transform.scale, offset_x=transform.offset_x, offset_y=transform.offset_y)
        if transform is not None
        else evaluate_callout_local_transform(callout, timeline_time)
    )
    op = (
        min(1.0, max(0.0, float(opacity)))
        if opacity is not None
        else evaluate_callout_local_opacity(callout, timeline_time)
    )
    local_t = min(callout.duration, max(0.0, float(timeline_time) - callout.timeline_start))
    callout.offset_x = tf.offset_x
    callout.offset_y = tf.offset_y
    callout.scale = tf.scale
    callout.opacity = op

    existing = find_callout_keyframe_at(
        callout,
        callout.timeline_start + local_t,
        tolerance_sec=max(0.0, float(tolerance_sec)),
    )
    if existing is not None:
        existing.scale = tf.scale
        existing.offset_x = tf.offset_x
        existing.offset_y = tf.offset_y
        existing.opacity = op
        return existing

    created = TransformKeyframe(
        time_offset=local_t,
        offset_x=tf.offset_x,
        offset_y=tf.offset_y,
        scale=tf.scale,
        opacity=op,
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
    callout.keyframes = [kf for kf in callout.keyframes if kf is not target]
    if not callout.keyframes:
        callout.offset_x = current_tf.offset_x
        callout.offset_y = current_tf.offset_y
        callout.scale = current_tf.scale
        callout.opacity = current_op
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
    """Clear all keyframes on callout while preserving its evaluated local Transform and opacity."""
    if not callout.keyframes:
        return False
    tf = evaluate_callout_local_transform(callout, timeline_time)
    op = evaluate_callout_local_opacity(callout, timeline_time)
    callout.keyframes = []
    callout.offset_x = tf.offset_x
    callout.offset_y = tf.offset_y
    callout.scale = tf.scale
    callout.opacity = op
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
    blend_mode: BlendMode | str | None = None,
    style: CalloutStyle | str | None = None,
    color: str | None = None,
    text_color: str | None = None,
    font_size: int | None = None,
    attached_clip_id: Any = _UNSET,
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
