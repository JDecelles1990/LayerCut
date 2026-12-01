"""Pure-Python motion-tracking trajectory smoothing, RDP simplification, and pin binding."""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass

from layercut.core.models import (
    CanvasCallout,
    Clip,
    Project,
    Transform,
    TransformKeyframe,
    evaluate_callout_local_opacity,
    evaluate_callout_local_transform,
    evaluate_callout_state,
    evaluate_clip_opacity,
    evaluate_clip_transform,
)

_EPSILON = 1e-6


@dataclass(frozen=True)
class TrackSample:
    """A single tracked subject sample in project canvas pixels at timeline_time."""

    timeline_time: float
    canvas_x: float
    canvas_y: float
    box_w: float = 0.0
    box_h: float = 0.0
    confidence: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "timeline_time", max(0.0, float(self.timeline_time)))
        object.__setattr__(self, "canvas_x", float(self.canvas_x))
        object.__setattr__(self, "canvas_y", float(self.canvas_y))
        object.__setattr__(self, "box_w", max(0.0, float(self.box_w)))
        object.__setattr__(self, "box_h", max(0.0, float(self.box_h)))
        object.__setattr__(self, "confidence", min(1.0, max(0.0, float(self.confidence))))


def _sort_and_dedup_samples(samples: Sequence[TrackSample]) -> list[TrackSample]:
    ordered = sorted(samples, key=lambda s: float(s.timeline_time))
    deduped: list[TrackSample] = []
    for sample in ordered:
        if deduped and abs(sample.timeline_time - deduped[-1].timeline_time) <= _EPSILON:
            deduped[-1] = sample
        else:
            deduped.append(sample)
    return deduped


def _clamp_spike(prev_v: float, cur_v: float, next_v: float) -> float:
    med = sorted((prev_v, cur_v, next_v))[1]
    threshold = max(4.0, 1.25 * abs(next_v - prev_v))
    if abs(cur_v - med) > threshold:
        return 0.5 * (prev_v + next_v)
    return cur_v


def smooth_track_samples(
    samples: Sequence[TrackSample],
    window: int = 5,
) -> list[TrackSample]:
    """Suppress single-frame spikes and apply symmetric zero-lag moving average smoothing."""
    deduped = _sort_and_dedup_samples(samples)
    n = len(deduped)
    if n <= 2:
        return deduped

    # Stage 1: 3-point median outlier clamp on interior samples.
    despiked: list[TrackSample] = [deduped[0]]
    for i in range(1, n - 1):
        p = deduped[i - 1]
        c = deduped[i]
        nx = deduped[i + 1]
        despiked.append(
            TrackSample(
                timeline_time=c.timeline_time,
                canvas_x=_clamp_spike(p.canvas_x, c.canvas_x, nx.canvas_x),
                canvas_y=_clamp_spike(p.canvas_y, c.canvas_y, nx.canvas_y),
                box_w=_clamp_spike(p.box_w, c.box_w, nx.box_w),
                box_h=_clamp_spike(p.box_h, c.box_h, nx.box_h),
                confidence=c.confidence,
            )
        )
    despiked.append(deduped[-1])

    half_w = max(0, int(window) // 2)
    if half_w == 0:
        return despiked

    # Stage 2: Symmetric shrinking-boundary moving average preserving endpoints and linear ramps.
    smoothed: list[TrackSample] = []
    for i in range(n):
        radius = min(half_w, i, n - 1 - i)
        if radius == 0:
            smoothed.append(despiked[i])
            continue
        span = despiked[i - radius : i + radius + 1]
        inv = 1.0 / float(len(span))
        c = despiked[i]
        smoothed.append(
            TrackSample(
                timeline_time=c.timeline_time,
                canvas_x=sum(s.canvas_x for s in span) * inv,
                canvas_y=sum(s.canvas_y for s in span) * inv,
                box_w=sum(s.box_w for s in span) * inv,
                box_h=sum(s.box_h for s in span) * inv,
                confidence=c.confidence,
            )
        )
    return smoothed


def _interpolate_sample_at(
    samples: Sequence[TrackSample],
    target_time: float,
) -> TrackSample:
    """Piecewise-linearly interpolate a TrackSample at target_time, clamping flat outside bounds."""
    t = float(target_time)
    if t <= samples[0].timeline_time:
        first = samples[0]
        return TrackSample(
            timeline_time=t,
            canvas_x=first.canvas_x,
            canvas_y=first.canvas_y,
            box_w=first.box_w,
            box_h=first.box_h,
            confidence=first.confidence,
        )
    if t >= samples[-1].timeline_time:
        last = samples[-1]
        return TrackSample(
            timeline_time=t,
            canvas_x=last.canvas_x,
            canvas_y=last.canvas_y,
            box_w=last.box_w,
            box_h=last.box_h,
            confidence=last.confidence,
        )

    for idx in range(len(samples) - 1):
        s0 = samples[idx]
        s1 = samples[idx + 1]
        if s0.timeline_time <= t <= s1.timeline_time:
            dt = s1.timeline_time - s0.timeline_time
            if dt <= 1e-9:
                return TrackSample(
                    timeline_time=t,
                    canvas_x=s1.canvas_x,
                    canvas_y=s1.canvas_y,
                    box_w=s1.box_w,
                    box_h=s1.box_h,
                    confidence=s1.confidence,
                )
            alpha = (t - s0.timeline_time) / dt
            return TrackSample(
                timeline_time=t,
                canvas_x=s0.canvas_x + (s1.canvas_x - s0.canvas_x) * alpha,
                canvas_y=s0.canvas_y + (s1.canvas_y - s0.canvas_y) * alpha,
                box_w=s0.box_w + (s1.box_w - s0.box_w) * alpha,
                box_h=s0.box_h + (s1.box_h - s0.box_h) * alpha,
                confidence=s0.confidence + (s1.confidence - s0.confidence) * alpha,
            )

    last = samples[-1]
    return TrackSample(
        timeline_time=t,
        canvas_x=last.canvas_x,
        canvas_y=last.canvas_y,
        box_w=last.box_w,
        box_h=last.box_h,
        confidence=last.confidence,
    )


def simplify_track_keyframes(
    samples: Sequence[TransformKeyframe | TrackSample],
    *,
    pos_tolerance_px: float = 2.5,
    scale_tolerance: float = 0.03,
    max_keyframes: int = 60,
) -> list[TransformKeyframe]:
    """Reduce dense motion samples via priority-queue Ramer-Douglas-Peucker simplification."""
    if not samples:
        return []

    raw_points: list[tuple[float, float, float, float, float, float, str | None]] = []
    for item in samples:
        if isinstance(item, TransformKeyframe):
            raw_points.append(
                (
                    float(item.time_offset),
                    float(item.offset_x),
                    float(item.offset_y),
                    float(item.scale),
                    float(item.opacity),
                    float(item.rotation_deg),
                    item.text_color,
                )
            )
        else:
            raw_points.append(
                (
                    max(0.0, float(item.timeline_time)),
                    float(item.canvas_x),
                    float(item.canvas_y),
                    1.0,
                    1.0,
                    0.0,
                    None,
                )
            )

    raw_points.sort(key=lambda p: p[0])
    pts: list[tuple[float, float, float, float, float, float, str | None]] = []
    for pt in raw_points:
        if pts and abs(pt[0] - pts[-1][0]) <= _EPSILON:
            pts[-1] = pt
        else:
            pts.append(pt)

    n = len(pts)
    if n <= 2:
        return [
            TransformKeyframe(
                time_offset=p[0],
                offset_x=p[1],
                offset_y=p[2],
                scale=p[3],
                opacity=p[4],
                rotation_deg=p[5],
                text_color=p[6],
            )
            for p in pts
        ]

    pos_tol = max(1e-6, float(pos_tolerance_px))
    sc_tol = max(1e-6, float(scale_tolerance))
    op_tol = 0.02
    rot_tol = 0.5
    cap = max(2, int(max_keyframes))

    def _max_interval_error(lo: int, hi: int) -> tuple[float, int]:
        if hi - lo <= 1:
            return 0.0, lo
        t0, x0, y0, s0, o0, r0, _c0 = pts[lo]
        t1, x1, y1, s1, o1, r1, _c1 = pts[hi]
        dt = t1 - t0
        best_err = -1.0
        best_idx = lo + 1
        for idx in range(lo + 1, hi):
            ti, xi, yi, si, oi, ri, _ci = pts[idx]
            alpha = ((ti - t0) / dt) if dt > 1e-9 else 0.0
            px = x0 + (x1 - x0) * alpha
            py = y0 + (y1 - y0) * alpha
            ps = s0 + (s1 - s0) * alpha
            po = o0 + (o1 - o0) * alpha
            pr = r0 + (r1 - r0) * alpha
            err = max(
                math.hypot(xi - px, yi - py) / pos_tol,
                abs(si - ps) / sc_tol,
                abs(oi - po) / op_tol,
                abs(ri - pr) / rot_tol,
            )
            if err > best_err:
                best_err = err
                best_idx = idx
        return best_err, best_idx

    kept: set[int] = {0, n - 1}
    heap: list[tuple[float, int, int, int]] = []
    err0, split0 = _max_interval_error(0, n - 1)
    if err0 > 1.0:
        heapq.heappush(heap, (-err0, 0, n - 1, split0))

    while heap and len(kept) < cap:
        neg_err, lo, hi, split_idx = heapq.heappop(heap)
        if -neg_err <= 1.0:
            break
        kept.add(split_idx)
        err_l, sp_l = _max_interval_error(lo, split_idx)
        if err_l > 1.0:
            heapq.heappush(heap, (-err_l, lo, split_idx, sp_l))
        err_r, sp_r = _max_interval_error(split_idx, hi)
        if err_r > 1.0:
            heapq.heappush(heap, (-err_r, split_idx, hi, sp_r))

    return [
        TransformKeyframe(
            time_offset=pts[i][0],
            offset_x=pts[i][1],
            offset_y=pts[i][2],
            scale=pts[i][3],
            opacity=pts[i][4],
            rotation_deg=pts[i][5],
            text_color=pts[i][6],
        )
        for i in sorted(kept)
    ]


def _build_window_keyframes(
    smoothed: Sequence[TrackSample],
    *,
    window_start: float,
    window_duration: float,
    anchor_time: float,
    init_offset_x: float,
    init_offset_y: float,
    init_scale: float,
    init_opacity: float,
    min_scale: float,
    max_scale: float,
    track_scale: bool,
    pos_tolerance_px: float,
    scale_tolerance: float,
    max_keyframes: int,
    init_rotation_deg: float = 0.0,
) -> list[TransformKeyframe]:
    window_end = window_start + window_duration
    anchor_t = min(window_end, max(window_start, float(anchor_time)))
    anchor_sample = _interpolate_sample_at(smoothed, anchor_t)
    anchor_area = float(anchor_sample.box_w) * float(anchor_sample.box_h)

    knot_times: list[float] = [window_start]
    for s in smoothed:
        if window_start + _EPSILON < s.timeline_time < window_end - _EPSILON:
            knot_times.append(s.timeline_time)
    if window_start + _EPSILON < anchor_t < window_end - _EPSILON:
        knot_times.append(anchor_t)
    knot_times.append(window_end)
    knot_times.sort()

    dedup_times: list[float] = []
    for kt in knot_times:
        if dedup_times and abs(kt - dedup_times[-1]) <= _EPSILON:
            continue
        dedup_times.append(kt)

    dense_kfs: list[TransformKeyframe] = []
    for kt in dedup_times:
        s = _interpolate_sample_at(smoothed, kt)
        dx = s.canvas_x - anchor_sample.canvas_x
        dy = s.canvas_y - anchor_sample.canvas_y

        # Safeguard #2: guard against near-zero box area and clamp relative scale ratios [0.2x, 4.0x].
        if track_scale and anchor_area > 4.0:
            s_area = float(s.box_w) * float(s.box_h)
            if s_area > 4.0:
                rel_scale = min(4.0, max(0.2, math.sqrt(s_area / anchor_area)))
            else:
                rel_scale = 1.0
        else:
            rel_scale = 1.0

        eff_scale = min(max_scale, max(min_scale, init_scale * rel_scale))
        local_t = min(window_duration, max(0.0, kt - window_start))
        dense_kfs.append(
            TransformKeyframe(
                time_offset=local_t,
                offset_x=init_offset_x + dx,
                offset_y=init_offset_y + dy,
                scale=eff_scale,
                opacity=init_opacity,
                rotation_deg=init_rotation_deg,
            )
        )

    return simplify_track_keyframes(
        dense_kfs,
        pos_tolerance_px=pos_tolerance_px,
        scale_tolerance=scale_tolerance,
        max_keyframes=max_keyframes,
    )


def apply_tracked_path_to_clip(
    clip: Clip,
    canvas_samples: Sequence[TrackSample],
    *,
    anchor_time: float,
    track_scale: bool = False,
    clear_existing: bool = True,
    pos_tolerance_px: float = 2.5,
    scale_tolerance: float = 0.03,
    max_keyframes: int = 60,
    smooth_window: int = 5,
) -> list[TransformKeyframe]:
    """Smooth, simplify, and apply tracked motion keyframes onto clip preserving its anchor offset."""
    if not canvas_samples:
        return list(clip.keyframes)

    smoothed = smooth_track_samples(canvas_samples, window=smooth_window)
    init_tf = evaluate_clip_transform(clip, anchor_time)
    init_op = evaluate_clip_opacity(clip, anchor_time)

    new_kfs = _build_window_keyframes(
        smoothed,
        window_start=clip.timeline_start,
        window_duration=clip.duration,
        anchor_time=anchor_time,
        init_offset_x=init_tf.offset_x,
        init_offset_y=init_tf.offset_y,
        init_scale=init_tf.scale,
        init_opacity=init_op,
        min_scale=0.05,
        max_scale=10.0,
        track_scale=track_scale,
        pos_tolerance_px=pos_tolerance_px,
        scale_tolerance=scale_tolerance,
        max_keyframes=max_keyframes,
        init_rotation_deg=init_tf.rotation_deg,
    )

    if clear_existing or not clip.keyframes:
        clip.keyframes = new_kfs
    else:
        span_lo = max(0.0, smoothed[0].timeline_time - clip.timeline_start)
        span_hi = min(clip.duration, smoothed[-1].timeline_time - clip.timeline_start)
        kept = [
            kf
            for kf in clip.keyframes
            if kf.time_offset < span_lo - _EPSILON or kf.time_offset > span_hi + _EPSILON
        ]
        merged = sorted(kept + new_kfs, key=lambda k: k.time_offset)
        clip.keyframes = merged

    anchor_tf = evaluate_clip_transform(clip, anchor_time)
    clip.transform = Transform(
        scale=anchor_tf.scale,
        offset_x=anchor_tf.offset_x,
        offset_y=anchor_tf.offset_y,
        rotation_deg=anchor_tf.rotation_deg,
    )
    clip.opacity = evaluate_clip_opacity(clip, anchor_time)
    return list(clip.keyframes)


def apply_tracked_path_to_callout(
    callout: CanvasCallout,
    canvas_samples: Sequence[TrackSample],
    *,
    anchor_time: float,
    track_scale: bool = False,
    clear_existing: bool = True,
    project: Project | None = None,
    pos_tolerance_px: float = 2.5,
    scale_tolerance: float = 0.03,
    max_keyframes: int = 60,
    smooth_window: int = 5,
) -> list[TransformKeyframe]:
    """Smooth, simplify, and apply world-space tracked keyframes onto callout preserving offset."""
    if not canvas_samples:
        return list(callout.keyframes)

    smoothed = smooth_track_samples(canvas_samples, window=smooth_window)
    if project is not None:
        state = evaluate_callout_state(callout, project, anchor_time)
        if state is not None:
            init_ox = state.offset_x
            init_oy = state.offset_y
            init_scale = state.scale
            init_op = state.opacity
            init_rot = state.rotation_deg
        else:
            local_tf = evaluate_callout_local_transform(callout, anchor_time)
            init_ox = local_tf.offset_x
            init_oy = local_tf.offset_y
            init_scale = local_tf.scale
            init_op = evaluate_callout_local_opacity(callout, anchor_time)
            init_rot = local_tf.rotation_deg
    else:
        local_tf = evaluate_callout_local_transform(callout, anchor_time)
        init_ox = local_tf.offset_x
        init_oy = local_tf.offset_y
        init_scale = local_tf.scale
        init_op = evaluate_callout_local_opacity(callout, anchor_time)
        init_rot = local_tf.rotation_deg

    # Detach from parent clip so world-space tracked keyframes are never double-offset.
    callout.attached_clip_id = None

    new_kfs = _build_window_keyframes(
        smoothed,
        window_start=callout.timeline_start,
        window_duration=callout.duration,
        anchor_time=anchor_time,
        init_offset_x=init_ox,
        init_offset_y=init_oy,
        init_scale=init_scale,
        init_opacity=init_op,
        min_scale=0.1,
        max_scale=5.0,
        track_scale=track_scale,
        pos_tolerance_px=pos_tolerance_px,
        scale_tolerance=scale_tolerance,
        max_keyframes=max_keyframes,
        init_rotation_deg=init_rot,
    )

    if clear_existing or not callout.keyframes:
        callout.keyframes = new_kfs
    else:
        span_lo = max(0.0, smoothed[0].timeline_time - callout.timeline_start)
        span_hi = min(callout.duration, smoothed[-1].timeline_time - callout.timeline_start)
        kept = [
            kf
            for kf in callout.keyframes
            if kf.time_offset < span_lo - _EPSILON or kf.time_offset > span_hi + _EPSILON
        ]
        callout.keyframes = sorted(kept + new_kfs, key=lambda k: k.time_offset)

    anchor_tf = evaluate_callout_local_transform(callout, anchor_time)
    callout.offset_x = anchor_tf.offset_x
    callout.offset_y = anchor_tf.offset_y
    callout.scale = anchor_tf.scale
    callout.rotation_deg = anchor_tf.rotation_deg
    callout.opacity = evaluate_callout_local_opacity(callout, anchor_time)
    return list(callout.keyframes)
