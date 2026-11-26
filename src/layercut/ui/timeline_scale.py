"""Pure-Python timeline coordinate scale, zoom, snapping, and ruler tick math."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from layercut.core.models import Project

_RULER_STEPS_SEC = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0)


@dataclass
class TimelineScale:
    """Single source of truth for timeline pixel-to-seconds conversions and zoom."""

    pixels_per_second: float = 100.0
    min_pps: float = 10.0
    max_pps: float = 1000.0
    header_width_px: float = 148.0
    scroll_x_px: float = 0.0

    def __post_init__(self) -> None:
        if self.min_pps <= 0.0 or self.max_pps < self.min_pps:
            raise ValueError(
                f"Invalid zoom bounds: min_pps={self.min_pps}, max_pps={self.max_pps}"
            )
        self.pixels_per_second = min(self.max_pps, max(self.min_pps, float(self.pixels_per_second)))
        self.header_width_px = max(0.0, float(self.header_width_px))
        self.scroll_x_px = max(0.0, float(self.scroll_x_px))

    def seconds_to_px(self, seconds: float) -> float:
        """Convert a duration in seconds to horizontal pixels."""
        return float(seconds) * self.pixels_per_second

    def px_to_seconds(self, px: float) -> float:
        """Convert a pixel delta to seconds."""
        return float(px) / self.pixels_per_second

    def time_to_x(self, time_sec: float) -> float:
        """Map a timeline timestamp in seconds to widget X coordinate in pixels."""
        return self.header_width_px + self.seconds_to_px(time_sec) - self.scroll_x_px

    def x_to_time(self, x_px: float, *, clamp_non_negative: bool = True) -> float:
        """Map a widget X coordinate in pixels to timeline timestamp in seconds."""
        raw = self.px_to_seconds(float(x_px) - self.header_width_px + self.scroll_x_px)
        return max(0.0, raw) if clamp_non_negative else raw

    def set_scroll_x(self, scroll_x_px: float) -> None:
        """Set horizontal scroll offset clamped to >= 0."""
        self.scroll_x_px = max(0.0, float(scroll_x_px))

    def set_zoom(self, pps: float, *, anchor_x_px: float | None = None) -> None:
        """Set pixels_per_second clamped to [min_pps, max_pps], optionally keeping anchor_x fixed."""
        new_pps = min(self.max_pps, max(self.min_pps, float(pps)))
        if anchor_x_px is not None and anchor_x_px >= self.header_width_px:
            anchor_time = self.x_to_time(anchor_x_px, clamp_non_negative=True)
            self.pixels_per_second = new_pps
            self.scroll_x_px = max(
                0.0,
                self.seconds_to_px(anchor_time) - (float(anchor_x_px) - self.header_width_px),
            )
        else:
            self.pixels_per_second = new_pps

    def zoom_by(self, factor: float, *, anchor_x_px: float | None = None) -> None:
        """Scale pixels_per_second multiplicatively around an optional widget X anchor."""
        self.set_zoom(self.pixels_per_second * float(factor), anchor_x_px=anchor_x_px)

    def snap_time(
        self,
        time_sec: float,
        targets: Iterable[float],
        *,
        threshold_px: float = 8.0,
    ) -> float:
        """Snap time_sec to the nearest target within threshold_px, else return clamped time."""
        clamped = max(0.0, float(time_sec))
        threshold_sec = self.px_to_seconds(max(0.0, float(threshold_px)))
        best_target: float | None = None
        best_dist = float("inf")
        for target in targets:
            candidate = max(0.0, float(target))
            dist = abs(clamped - candidate)
            if dist <= threshold_sec and dist < best_dist:
                best_dist = dist
                best_target = candidate
        return best_target if best_target is not None else clamped

    def project_snap_targets(
        self,
        project: Project | None,
        *,
        playhead_sec: float | None = None,
        exclude_clip_id: str | None = None,
        exclude_marker_id: str | None = None,
        exclude_callout_id: str | None = None,
    ) -> list[float]:
        """Collect clip boundaries, callout boundaries, marker pins, and optional playhead."""
        targets: list[float] = [0.0]
        if playhead_sec is not None:
            targets.append(max(0.0, float(playhead_sec)))
        if project is None:
            return targets
        for track in project.tracks:
            for clip in track.clips:
                if exclude_clip_id is not None and clip.id == exclude_clip_id:
                    continue
                targets.append(clip.timeline_start)
                targets.append(clip.timeline_end)
        for callout in project.callouts:
            if exclude_callout_id is not None and callout.id == exclude_callout_id:
                continue
            targets.append(callout.timeline_start)
            targets.append(callout.timeline_end)
        for marker in project.markers:
            if exclude_marker_id is not None and marker.id == exclude_marker_id:
                continue
            targets.append(marker.time_sec)
        return targets

    def content_width_px(
        self,
        project_duration: float,
        *,
        viewport_width_px: float = 0.0,
        tail_seconds: float = 10.0,
    ) -> int:
        """Return the scrollable track area width in pixels."""
        track_viewport = max(0.0, float(viewport_width_px) - self.header_width_px)
        min_span_sec = max(5.0, float(project_duration) + max(0.0, float(tail_seconds)))
        return max(int(math.ceil(track_viewport)), int(math.ceil(self.seconds_to_px(min_span_sec))))

    def ruler_ticks(self, viewport_width_px: float) -> list[tuple[float, float, bool]]:
        """Generate adaptive (time_sec, x_px, is_major) ruler ticks for the visible range."""
        if viewport_width_px <= self.header_width_px:
            return []

        major_step = _RULER_STEPS_SEC[-1]
        for candidate in _RULER_STEPS_SEC:
            if self.seconds_to_px(candidate) >= 72.0:
                major_step = candidate
                break

        minor_divisions = 5 if self.seconds_to_px(major_step / 5.0) >= 12.0 else 2
        minor_step = major_step / minor_divisions

        start_time = max(0.0, self.x_to_time(self.header_width_px, clamp_non_negative=True))
        end_time = max(start_time, self.x_to_time(viewport_width_px, clamp_non_negative=True))

        first_idx = max(0, int(math.floor(start_time / minor_step)))
        last_idx = int(math.ceil(end_time / minor_step)) + 1

        ticks: list[tuple[float, float, bool]] = []
        for idx in range(first_idx, last_idx + 1):
            t = idx * minor_step
            x = self.time_to_x(t)
            if x < self.header_width_px - 1.0 or x > viewport_width_px + 1.0:
                continue
            is_major = (idx % minor_divisions) == 0
            ticks.append((t, x, is_major))
        return ticks
