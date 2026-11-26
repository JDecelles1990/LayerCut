"""Pure-Python timeline editing operations, overlap prevention, and track helpers."""

from __future__ import annotations

from pathlib import Path

from layercut.core.media_probe import MediaInfo
from layercut.core.models import (
    MAX_AUDIO_TRACKS,
    MAX_VIDEO_TRACKS,
    Clip,
    Project,
    ResolutionPreset,
    Track,
    TrackKind,
    Transform,
)

EPSILON = 1e-6
DEFAULT_IMAGE_DURATION = 3.0
MIN_CLIP_DURATION = 1.0 / 60.0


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
    clip.timeline_start = new_start
    clip.duration = max(min_duration, old_end - new_start)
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
    clip.duration = max(min_duration, new_end - clip.timeline_start)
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

    clip.duration = left_duration
    right_clip = Clip(
        source_path=clip.source_path,
        timeline_start=cut,
        duration=right_duration,
        source_in=right_source_in,
        opacity=clip.opacity,
        blend_mode=clip.blend_mode,
        transform=Transform(
            scale=clip.transform.scale,
            offset_x=clip.transform.offset_x,
            offset_y=clip.transform.offset_y,
        ),
        has_audio=clip.has_audio,
        volume=clip.volume,
        muted=clip.muted,
    )
    track.clips.append(right_clip)
    track.clips.sort(key=lambda c: (c.timeline_start, c.id))
    return clip, right_clip


def delete_clip(project: Project, clip_id: str) -> bool:
    """Remove clip_id from its track; return True if a clip was deleted."""
    for track in project.tracks:
        before = len(track.clips)
        track.clips = [c for c in track.clips if c.id != clip_id]
        if len(track.clips) < before:
            return True
    return False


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
