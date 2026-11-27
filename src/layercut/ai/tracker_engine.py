"""Local OpenCV CSRT + Optical Flow motion tracker with lazy cv2 import and PyAV decoding."""

from __future__ import annotations

import importlib.util
import math
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import av
import numpy as np

from layercut.ai.hand_detector import HandDetection, HandDetector, OnnxHandDetector
from layercut.ai.matte_engine import _apply_rotation_ccw, _resolve_frame_rotation_ccw
from layercut.ai.model_manager import AiError, AiRuntimeUnavailableError
from layercut.core.media_probe import IMAGE_EXTENSIONS, MediaInfo
from layercut.core.models import Clip, HandAnchor, HandSide, evaluate_clip_transform
from layercut.core.tracking import TrackSample
from layercut.preview.compositor import compute_layer_placement
from layercut.preview.proxy_decoder import MAX_PREVIEW_HEIGHT, compute_proxy_dimensions


class TrackingCancelledError(AiError):
    """Raised when an active object-tracking pass is cancelled."""


def probe_tracker_available() -> bool:
    """Return True if cv2 is installed without importing cv2 at module load time."""
    return importlib.util.find_spec("cv2") is not None


def probe_hand_tracker_available() -> bool:
    """Return True if onnxruntime and cv2 are installed without importing them."""
    return (
        importlib.util.find_spec("onnxruntime") is not None
        and importlib.util.find_spec("cv2") is not None
    )


def _import_cv2() -> Any:
    """Lazy-import cv2 so core/render/UI stay decoupled when tracking extras are absent."""
    try:
        import cv2
    except ImportError as exc:
        raise AiRuntimeUnavailableError(
            "Smart Object Tracking requires opencv-contrib-python-headless. "
            "Install with: uv sync --extra track"
        ) from exc
    return cv2


@dataclass(frozen=True)
class TrackSelection:
    """Canvas-space subject pick (click point or drag box) at anchor_time."""

    anchor_time: float
    canvas_x: float
    canvas_y: float
    canvas_box_w: float = 0.0
    canvas_box_h: float = 0.0
    has_pick_point: bool = True


@dataclass(frozen=True)
class TrackProgress:
    """Live progress snapshot emitted during background object tracking."""

    stage: str
    completed_steps: int
    total_steps: int
    fraction: float
    fps: float
    direction: str = "forward"


@runtime_checkable
class ObjectTrackerEngine(Protocol):
    """Protocol for local OpenCV or test-mocked object motion trackers."""

    def track_clip(
        self,
        clip: Clip,
        selection: TrackSelection,
        canvas_size: tuple[int, int],
        *,
        media_info: MediaInfo | None = None,
        bidirectional: bool = True,
        sample_fps: float = 15.0,
        on_progress: Callable[[TrackProgress], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[TrackSample]: ...


def _create_csrt_tracker(cv2_mod: Any) -> Any | None:
    factory = getattr(cv2_mod, "TrackerCSRT_create", None)
    if callable(factory):
        return factory()
    legacy = getattr(cv2_mod, "legacy", None)
    legacy_factory = getattr(legacy, "TrackerCSRT_create", None) if legacy is not None else None
    if callable(legacy_factory):
        return legacy_factory()
    return None


def _frame_to_upright_bgr(
    frame: Any,
    stream: Any,
    *,
    max_height: int,
    rotation: int | None,
) -> np.ndarray:
    pw, ph = compute_proxy_dimensions(frame.width, frame.height, max_height)
    reformatted = frame.reformat(width=pw, height=ph, format="bgr24")
    rot_ccw = _resolve_frame_rotation_ccw(frame, stream, rotation)
    return _apply_rotation_ccw(reformatted.to_ndarray(), rot_ccw)


def _decode_upright_still_bgr(
    src_path: Path,
    *,
    max_height: int,
    rotation: int | None,
) -> np.ndarray:
    with av.open(str(src_path)) as container:
        if not container.streams.video:
            raise AiError(f"No video stream in image: {src_path}")
        stream = container.streams.video[0]
        frame = next(container.decode(stream), None)
        if frame is None:
            raise AiError(f"Could not decode image frame from {src_path}")
        return _frame_to_upright_bgr(frame, stream, max_height=max_height, rotation=rotation)


def _iter_sampled_bgr_frames(
    src_path: Path,
    timeline_and_source_times_asc: list[tuple[float, float]],
    *,
    is_image: bool,
    rotation: int | None,
    max_height: int,
    cancel_event: threading.Event | None,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield upright <=540p BGR frames for ascending (timeline_t, source_t) targets in 1 pass."""
    if not timeline_and_source_times_asc:
        return

    if is_image:
        still = _decode_upright_still_bgr(src_path, max_height=max_height, rotation=rotation)
        for tl_t, _src_t in timeline_and_source_times_asc:
            if cancel_event is not None and cancel_event.is_set():
                raise TrackingCancelledError("Object tracking cancelled")
            yield tl_t, still
        return

    with av.open(str(src_path)) as container:
        if not container.streams.video:
            raise AiError(f"No video stream in media: {src_path}")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        time_base = float(stream.time_base) if stream.time_base else (1.0 / 30.0)
        start_pts = int(stream.start_time) if stream.start_time is not None else 0
        avg_rate = float(stream.average_rate) if stream.average_rate else 30.0
        vid_fps = avg_rate if avg_rate > 0.0 else 30.0
        half_frame = 0.5 / max(1.0, vid_fps)

        first_src_t = max(0.0, timeline_and_source_times_asc[0][1] - 0.05)
        if first_src_t > 0.0:
            target_pts = start_pts + int(first_src_t / time_base)
            try:
                container.seek(
                    target_pts,
                    backward=True,
                    any_frame=False,
                    stream=stream,
                )
            except av.AVError:
                pass

        target_idx = 0
        total_targets = len(timeline_and_source_times_asc)
        prev_frame: Any = None
        prev_pts_sec = -1.0
        prev_bgr: np.ndarray | None = None

        for frame in container.decode(stream):
            if cancel_event is not None and cancel_event.is_set():
                raise TrackingCancelledError("Object tracking cancelled")

            if frame.pts is not None:
                pts_sec = max(0.0, (frame.pts - start_pts) * time_base)
            else:
                pts_sec = max(0.0, prev_pts_sec + (1.0 / vid_fps))

            curr_bgr: np.ndarray | None = None
            while (
                target_idx < total_targets
                and pts_sec >= timeline_and_source_times_asc[target_idx][1] - half_frame
            ):
                tl_t, want_src_t = timeline_and_source_times_asc[target_idx]
                use_prev = (
                    prev_frame is not None
                    and abs(prev_pts_sec - want_src_t) < abs(pts_sec - want_src_t)
                )
                if use_prev:
                    if prev_bgr is None:
                        prev_bgr = _frame_to_upright_bgr(
                            prev_frame, stream, max_height=max_height, rotation=rotation
                        )
                    chosen_bgr = prev_bgr
                else:
                    if curr_bgr is None:
                        curr_bgr = _frame_to_upright_bgr(
                            frame, stream, max_height=max_height, rotation=rotation
                        )
                    chosen_bgr = curr_bgr
                yield tl_t, chosen_bgr
                target_idx += 1

            if target_idx >= total_targets:
                return

            prev_frame = frame
            prev_pts_sec = pts_sec
            prev_bgr = curr_bgr

        if target_idx < total_targets and prev_frame is not None:
            if prev_bgr is None:
                prev_bgr = _frame_to_upright_bgr(
                    prev_frame, stream, max_height=max_height, rotation=rotation
                )
            while target_idx < total_targets:
                if cancel_event is not None and cancel_event.is_set():
                    raise TrackingCancelledError("Object tracking cancelled")
                tl_t, _want_src_t = timeline_and_source_times_asc[target_idx]
                yield tl_t, prev_bgr
                target_idx += 1


class _HybridStepTracker:
    """Single-direction stateful CSRT tracker with forward-backward LK Optical Flow fallback."""

    def __init__(
        self,
        cv2_mod: Any,
        init_bgr: np.ndarray,
        init_box: tuple[float, float, float, float],
    ) -> None:
        self._cv2 = cv2_mod
        self._prev_gray = cv2_mod.cvtColor(init_bgr, cv2_mod.COLOR_BGR2GRAY)
        rx, ry, rw, rh = init_box
        self._box = (float(rx), float(ry), max(6.0, float(rw)), max(6.0, float(rh)))
        self._use_lk_only = min(self._box[2], self._box[3]) < 14.0
        self._csrt: Any = None

        if not self._use_lk_only:
            tracker = _create_csrt_tracker(cv2_mod)
            if tracker is not None:
                fh, fw = init_bgr.shape[:2]
                ix = min(max(0, int(round(rx))), max(0, fw - 4))
                iy = min(max(0, int(round(ry))), max(0, fh - 4))
                iw = min(max(4, int(round(rw))), fw - ix)
                ih = min(max(4, int(round(rh))), fh - iy)
                try:
                    tracker.init(init_bgr, (ix, iy, iw, ih))
                    self._csrt = tracker
                except Exception:
                    self._csrt = None
                    self._use_lk_only = True
            else:
                self._use_lk_only = True

    @staticmethod
    def _visible_fraction(
        bx: float,
        by: float,
        bw: float,
        bh: float,
        fw: int,
        fh: int,
    ) -> float:
        area = max(1e-6, bw * bh)
        ix0 = max(0.0, bx)
        iy0 = max(0.0, by)
        ix1 = min(float(fw), bx + bw)
        iy1 = min(float(fh), by + bh)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        return ((ix1 - ix0) * (iy1 - iy0)) / area

    def _lk_fallback_step(
        self,
        curr_gray: np.ndarray,
        max_jump: float,
    ) -> tuple[bool, tuple[float, float, float, float]]:
        cv2 = self._cv2
        fh, fw = curr_gray.shape[:2]
        bx, by, bw, bh = self._box

        pad = 3
        mx0 = max(0, int(math.floor(bx)) - pad)
        my0 = max(0, int(math.floor(by)) - pad)
        mx1 = min(fw, int(math.ceil(bx + bw)) + pad)
        my1 = min(fh, int(math.ceil(by + bh)) + pad)
        if mx1 - mx0 < 4 or my1 - my0 < 4:
            return False, self._box

        mask = np.zeros((fh, fw), dtype=np.uint8)
        mask[my0:my1, mx0:mx1] = 255
        pts0 = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=36,
            qualityLevel=0.04,
            minDistance=3,
            mask=mask,
        )
        if pts0 is None or len(pts0) < 4:
            xs = np.linspace(mx0 + 0.5, mx1 - 1.5, 5, dtype=np.float32)
            ys = np.linspace(my0 + 0.5, my1 - 1.5, 5, dtype=np.float32)
            gx, gy = np.meshgrid(xs, ys)
            pts0 = np.stack([gx.ravel(), gy.ravel()], axis=1)[:, None, :]

        lk_params = {
            "winSize": (21, 21),
            "maxLevel": 3,
            "criteria": (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                20,
                0.03,
            ),
        }
        pts1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, curr_gray, pts0, None, **lk_params
        )
        if pts1 is None or st_fwd is None:
            return False, self._box

        pts0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray, self._prev_gray, pts1, None, **lk_params
        )
        if pts0_back is None or st_bwd is None:
            return False, self._box

        p0 = pts0.reshape(-1, 2)
        p1 = pts1.reshape(-1, 2)
        p0_b = pts0_back.reshape(-1, 2)
        fb_err = np.hypot(p0[:, 0] - p0_b[:, 0], p0[:, 1] - p0_b[:, 1])
        valid = (
            (st_fwd.ravel() == 1)
            & (st_bwd.ravel() == 1)
            & (fb_err < 2.5)
            & (p1[:, 0] >= 0.0)
            & (p1[:, 0] <= float(fw - 1))
            & (p1[:, 1] >= 0.0)
            & (p1[:, 1] <= float(fh - 1))
        )
        if int(valid.sum()) < 3:
            return False, self._box

        good0 = p0[valid]
        good1 = p1[valid]
        dx = float(np.median(good1[:, 0] - good0[:, 0]))
        dy = float(np.median(good1[:, 1] - good0[:, 1]))
        if not (math.isfinite(dx) and math.isfinite(dy)) or math.hypot(dx, dy) > max_jump:
            return False, self._box

        nbx = bx + dx
        nby = by + dy
        if self._visible_fraction(nbx, nby, bw, bh, fw, fh) < 0.25:
            return False, self._box
        return True, (nbx, nby, bw, bh)

    def step(self, frame_bgr: np.ndarray) -> tuple[bool, tuple[float, float, float, float], float]:
        cv2 = self._cv2
        curr_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        fh, fw = curr_gray.shape[:2]
        prev_cx = self._box[0] + self._box[2] * 0.5
        prev_cy = self._box[1] + self._box[3] * 0.5
        max_jump = 0.45 * math.hypot(fw, fh)

        if not self._use_lk_only and self._csrt is not None:
            try:
                ok, raw_box = self._csrt.update(frame_bgr)
            except Exception:
                ok = False
                raw_box = (0.0, 0.0, 0.0, 0.0)

            if ok and len(raw_box) == 4:
                bx, by, bw, bh = (float(v) for v in raw_box)
                finite = all(math.isfinite(v) for v in (bx, by, bw, bh))
                if (
                    finite
                    and 4.0 <= bw <= fw * 1.5
                    and 4.0 <= bh <= fh * 1.5
                    and self._visible_fraction(bx, by, bw, bh, fw, fh) >= 0.25
                ):
                    cx = bx + bw * 0.5
                    cy = by + bh * 0.5
                    if math.hypot(cx - prev_cx, cy - prev_cy) <= max_jump:
                        self._box = (bx, by, bw, bh)
                        self._prev_gray = curr_gray
                        return True, self._box, 1.0

        lk_ok, lk_box = self._lk_fallback_step(curr_gray, max_jump)
        if lk_ok:
            self._box = lk_box
            self._prev_gray = curr_gray
            self._use_lk_only = True
            return True, self._box, 0.75

        return False, self._box, 0.0


class OpenCvTrackerEngine:
    """Local OpenCV CSRT + LK Optical Flow engine operating on upright <=540p PyAV frames."""

    def __init__(
        self,
        *,
        max_proxy_height: int = MAX_PREVIEW_HEIGHT,
        reverse_chunk_seconds: float = 6.0,
    ) -> None:
        self._max_proxy_height = max(64, int(max_proxy_height))
        self._reverse_chunk_seconds = max(0.25, float(reverse_chunk_seconds))
        self._face_cascade: Any = None
        self._face_cascade_loaded = False
        self._last_reverse_chunk_count: int = 0

    @property
    def last_reverse_chunk_count(self) -> int:
        """Number of bounded reverse windows processed on the most recent track_clip call."""
        return self._last_reverse_chunk_count

    def _get_face_cascade(self, cv2_mod: Any) -> Any | None:
        if self._face_cascade_loaded:
            return self._face_cascade
        self._face_cascade_loaded = True
        try:
            haar_dir = getattr(getattr(cv2_mod, "data", None), "haarcascades", "")
            if haar_dir:
                xml_path = Path(haar_dir) / "haarcascade_frontalface_default.xml"
                if xml_path.is_file():
                    cascade = cv2_mod.CascadeClassifier(str(xml_path))
                    if not cascade.empty():
                        self._face_cascade = cascade
        except Exception:
            self._face_cascade = None
        return self._face_cascade

    def _resolve_initial_roi(
        self,
        cv2_mod: Any,
        anchor_bgr: np.ndarray,
        fx: float,
        fy: float,
        req_fw: float,
        req_fh: float,
    ) -> tuple[float, float, float, float]:
        fh, fw = anchor_bgr.shape[:2]
        clamped_fx = min(float(fw - 1), max(0.0, fx))
        clamped_fy = min(float(fh - 1), max(0.0, fy))

        # Explicit user drag-box selection.
        if req_fw >= 6.0 and req_fh >= 6.0:
            rw = min(float(fw), max(8.0, req_fw))
            rh = min(float(fh), max(8.0, req_fh))
            rx = min(max(0.0, clamped_fx - rw * 0.5), float(fw) - rw)
            ry = min(max(0.0, clamped_fy - rh * 0.5), float(fh) - rh)
            return rx, ry, rw, rh

        # Click-to-track: 1) check Haar frontal face snap if a detected face contains the click.
        cascade = self._get_face_cascade(cv2_mod)
        if cascade is not None:
            try:
                gray = cv2_mod.cvtColor(anchor_bgr, cv2_mod.COLOR_BGR2GRAY)
                faces = cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.15,
                    minNeighbors=4,
                    minSize=(24, 24),
                )
                containing = [
                    (float(bx), float(by), float(bw), float(bh))
                    for (bx, by, bw, bh) in faces
                    if bx <= clamped_fx <= (bx + bw) and by <= clamped_fy <= (by + bh)
                ]
                if containing:
                    containing.sort(key=lambda b: b[2] * b[3])
                    return containing[0]
            except Exception:
                pass

        # Click-to-track: 2) check compact connected-color patch around click, else ~12% auto-box.
        default_side = float(max(24, int(round(fw * 0.12))))
        search_half = int(round(default_side * 0.85))
        sx0 = max(0, int(round(clamped_fx)) - search_half)
        sy0 = max(0, int(round(clamped_fy)) - search_half)
        sx1 = min(fw, int(round(clamped_fx)) + search_half)
        sy1 = min(fh, int(round(clamped_fy)) + search_half)
        if sx1 - sx0 >= 12 and sy1 - sy0 >= 12:
            patch = anchor_bgr[sy0:sy1, sx0:sx1].astype(np.int16)
            seed_bgr = anchor_bgr[int(round(clamped_fy)), int(round(clamped_fx))].astype(np.int16)
            sim_mask = (np.max(np.abs(patch - seed_bgr[None, None, :]), axis=2) <= 28).astype(
                np.uint8
            )
            num_labels, labels, stats, _ = cv2_mod.connectedComponentsWithStats(
                sim_mask, connectivity=8
            )
            local_x = min(sx1 - sx0 - 1, max(0, int(round(clamped_fx)) - sx0))
            local_y = min(sy1 - sy0 - 1, max(0, int(round(clamped_fy)) - sy0))
            lbl = int(labels[local_y, local_x])
            if 0 < lbl < num_labels:
                cx0 = int(stats[lbl, cv2_mod.CC_STAT_LEFT])
                cy0 = int(stats[lbl, cv2_mod.CC_STAT_TOP])
                cw = int(stats[lbl, cv2_mod.CC_STAT_WIDTH])
                ch = int(stats[lbl, cv2_mod.CC_STAT_HEIGHT])
                touches_all_edges = (
                    cx0 == 0 and cy0 == 0 and cw >= (sx1 - sx0) and ch >= (sy1 - sy0)
                )
                if not touches_all_edges and 10 <= cw <= search_half * 2 - 2 and 10 <= ch <= search_half * 2 - 2:
                    pad = 4.0
                    rw = min(float(fw), max(14.0, float(cw) + pad * 2.0))
                    rh = min(float(fh), max(14.0, float(ch) + pad * 2.0))
                    rx = min(max(0.0, float(sx0 + cx0) - pad), float(fw) - rw)
                    ry = min(max(0.0, float(sy0 + cy0) - pad), float(fh) - rh)
                    return rx, ry, rw, rh

        rw = min(float(fw), default_side)
        rh = min(float(fh), default_side)
        rx = min(max(0.0, clamped_fx - rw * 0.5), float(fw) - rw)
        ry = min(max(0.0, clamped_fy - rh * 0.5), float(fh) - rh)
        return rx, ry, rw, rh

    @staticmethod
    def _project_box_to_sample(
        clip: Clip,
        timeline_t: float,
        box: tuple[float, float, float, float],
        fw: int,
        fh: int,
        canvas_w: int,
        canvas_h: int,
        confidence: float,
    ) -> TrackSample:
        bx, by, bw, bh = box
        fx_c = bx + bw * 0.5
        fy_c = by + bh * 0.5
        ref_tf = evaluate_clip_transform(clip, timeline_t)
        pl = compute_layer_placement(fw, fh, canvas_w, canvas_h, ref_tf, fit_to_canvas=True)
        cx = (pl.u0 + (fx_c / float(max(1, fw))) * pl.u_size) * float(canvas_w)
        cy = (pl.v0 + (fy_c / float(max(1, fh))) * pl.v_size) * float(canvas_h)
        cbw = (bw / float(max(1, fw))) * pl.u_size * float(canvas_w)
        cbh = (bh / float(max(1, fh))) * pl.v_size * float(canvas_h)
        return TrackSample(
            timeline_time=timeline_t,
            canvas_x=cx,
            canvas_y=cy,
            box_w=cbw,
            box_h=cbh,
            confidence=confidence,
        )

    @staticmethod
    def _timeline_to_source_time(clip: Clip, timeline_t: float, *, is_image: bool) -> float:
        if is_image:
            return 0.0
        local_offset = max(0.0, min(clip.duration, timeline_t - clip.timeline_start))
        return max(0.0, clip.source_in + local_offset)

    def track_clip(
        self,
        clip: Clip,
        selection: TrackSelection,
        canvas_size: tuple[int, int],
        *,
        media_info: MediaInfo | None = None,
        bidirectional: bool = True,
        sample_fps: float = 15.0,
        on_progress: Callable[[TrackProgress], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[TrackSample]:
        """Track a selected ROI across clip and return canvas-projected TrackSamples."""
        if cancel_event is not None and cancel_event.is_set():
            raise TrackingCancelledError("Object tracking cancelled")

        cv2 = _import_cv2()
        src_path = Path(clip.source_path)
        if not src_path.is_file():
            raise FileNotFoundError(f"Reference clip media does not exist: {src_path}")

        canvas_w = max(1, int(canvas_size[0]))
        canvas_h = max(1, int(canvas_size[1]))
        is_image = (
            bool(media_info.is_image)
            if media_info is not None
            else (src_path.suffix.lower() in IMAGE_EXTENSIONS)
        )
        rotation = media_info.rotation if media_info is not None else None

        eff_fps = max(1.0, float(sample_fps))
        dt = 1.0 / eff_fps
        anchor_t = min(clip.timeline_end, max(clip.timeline_start, float(selection.anchor_time)))

        # Build forward (ascending) and optional backward (descending) sample timestamps.
        fwd_times: list[float] = []
        cur_t = anchor_t + dt
        while cur_t < clip.timeline_end - 1e-5:
            fwd_times.append(cur_t)
            cur_t += dt
        if clip.timeline_end > anchor_t + 1e-4:
            if not fwd_times or abs(fwd_times[-1] - clip.timeline_end) > 1e-4:
                fwd_times.append(clip.timeline_end)

        bwd_times_desc: list[float] = []
        if bidirectional and anchor_t > clip.timeline_start + 1e-4:
            cur_t = anchor_t - dt
            while cur_t > clip.timeline_start + 1e-5:
                bwd_times_desc.append(cur_t)
                cur_t -= dt
            if not bwd_times_desc or abs(bwd_times_desc[-1] - clip.timeline_start) > 1e-4:
                bwd_times_desc.append(clip.timeline_start)

        total_steps = 1 + len(fwd_times) + len(bwd_times_desc)
        completed_steps = 0
        t_wall0 = time.monotonic()
        self._last_reverse_chunk_count = 0

        # Decode anchor frame and initialize ROI.
        anchor_src_t = self._timeline_to_source_time(clip, anchor_t, is_image=is_image)
        anchor_pair = list(
            _iter_sampled_bgr_frames(
                src_path,
                [(anchor_t, anchor_src_t)],
                is_image=is_image,
                rotation=rotation,
                max_height=self._max_proxy_height,
                cancel_event=cancel_event,
            )
        )
        if not anchor_pair:
            raise AiError(f"Could not decode anchor frame at {anchor_t:.3f}s from {src_path}")

        anchor_bgr = anchor_pair[0][1]
        fh, fw = anchor_bgr.shape[:2]
        anchor_tf = evaluate_clip_transform(clip, anchor_t)
        anchor_pl = compute_layer_placement(
            fw, fh, canvas_w, canvas_h, anchor_tf, fit_to_canvas=True
        )
        fx = ((float(selection.canvas_x) / float(canvas_w)) - anchor_pl.u0) / max(
            1e-6, anchor_pl.u_size
        ) * float(fw)
        fy = ((float(selection.canvas_y) / float(canvas_h)) - anchor_pl.v0) / max(
            1e-6, anchor_pl.v_size
        ) * float(fh)
        req_fw = (float(selection.canvas_box_w) / float(canvas_w)) / max(
            1e-6, anchor_pl.u_size
        ) * float(fw)
        req_fh = (float(selection.canvas_box_h) / float(canvas_h)) / max(
            1e-6, anchor_pl.v_size
        ) * float(fh)

        init_roi = self._resolve_initial_roi(cv2, anchor_bgr, fx, fy, req_fw, req_fh)
        anchor_sample = self._project_box_to_sample(
            clip, anchor_t, init_roi, fw, fh, canvas_w, canvas_h, 1.0
        )
        completed_steps += 1
        if on_progress is not None:
            elapsed = max(1e-4, time.monotonic() - t_wall0)
            on_progress(
                TrackProgress(
                    stage="tracking",
                    completed_steps=completed_steps,
                    total_steps=total_steps,
                    fraction=min(0.99, completed_steps / float(total_steps)),
                    fps=completed_steps / elapsed,
                    direction="forward",
                )
            )

        # Forward pass: stream sequentially from anchor_t -> clip.timeline_end (O(1) frame RAM).
        fwd_samples: list[TrackSample] = []
        if fwd_times:
            if is_image:
                for ft in fwd_times:
                    if cancel_event is not None and cancel_event.is_set():
                        raise TrackingCancelledError("Object tracking cancelled")
                    fwd_samples.append(
                        self._project_box_to_sample(
                            clip, ft, init_roi, fw, fh, canvas_w, canvas_h, 1.0
                        )
                    )
                    completed_steps += 1
            else:
                fwd_tracker = _HybridStepTracker(cv2, anchor_bgr, init_roi)
                fwd_pairs = [
                    (ft, self._timeline_to_source_time(clip, ft, is_image=False))
                    for ft in fwd_times
                ]
                for ft, frame_bgr in _iter_sampled_bgr_frames(
                    src_path,
                    fwd_pairs,
                    is_image=False,
                    rotation=rotation,
                    max_height=self._max_proxy_height,
                    cancel_event=cancel_event,
                ):
                    ok, next_box, conf = fwd_tracker.step(frame_bgr)
                    completed_steps += 1
                    if not ok:
                        # Lost-track graceful stop: clamp cleanly instead of jumping to (0, 0).
                        break
                    fwd_samples.append(
                        self._project_box_to_sample(
                            clip, ft, next_box, fw, fh, canvas_w, canvas_h, conf
                        )
                    )
                    if on_progress is not None:
                        elapsed = max(1e-4, time.monotonic() - t_wall0)
                        on_progress(
                            TrackProgress(
                                stage="tracking",
                                completed_steps=completed_steps,
                                total_steps=total_steps,
                                fraction=min(0.99, completed_steps / float(total_steps)),
                                fps=completed_steps / elapsed,
                                direction="forward",
                            )
                        )

        # Safeguard #1: Backward pass in bounded time chunks so long clips stay low-memory.
        bwd_samples_desc: list[TrackSample] = []
        if bwd_times_desc:
            if is_image:
                for bt in bwd_times_desc:
                    if cancel_event is not None and cancel_event.is_set():
                        raise TrackingCancelledError("Object tracking cancelled")
                    bwd_samples_desc.append(
                        self._project_box_to_sample(
                            clip, bt, init_roi, fw, fh, canvas_w, canvas_h, 1.0
                        )
                    )
                    completed_steps += 1
            else:
                rev_tracker = _HybridStepTracker(cv2, anchor_bgr, init_roi)
                chunks_desc: list[list[float]] = []
                cur_chunk: list[float] = []
                chunk_head_t = bwd_times_desc[0]
                for bt in bwd_times_desc:
                    if cur_chunk and (chunk_head_t - bt) > self._reverse_chunk_seconds + 1e-6:
                        chunks_desc.append(cur_chunk)
                        cur_chunk = [bt]
                        chunk_head_t = bt
                    else:
                        cur_chunk.append(bt)
                if cur_chunk:
                    chunks_desc.append(cur_chunk)

                lost_reverse = False
                for chunk in chunks_desc:
                    if cancel_event is not None and cancel_event.is_set():
                        raise TrackingCancelledError("Object tracking cancelled")
                    asc_pairs = [
                        (bt, self._timeline_to_source_time(clip, bt, is_image=False))
                        for bt in reversed(chunk)
                    ]
                    chunk_frames = list(
                        _iter_sampled_bgr_frames(
                            src_path,
                            asc_pairs,
                            is_image=False,
                            rotation=rotation,
                            max_height=self._max_proxy_height,
                            cancel_event=cancel_event,
                        )
                    )
                    self._last_reverse_chunk_count += 1
                    try:
                        for bt, frame_bgr in reversed(chunk_frames):
                            if cancel_event is not None and cancel_event.is_set():
                                raise TrackingCancelledError("Object tracking cancelled")
                            ok, next_box, conf = rev_tracker.step(frame_bgr)
                            completed_steps += 1
                            if not ok:
                                lost_reverse = True
                                break
                            bwd_samples_desc.append(
                                self._project_box_to_sample(
                                    clip, bt, next_box, fw, fh, canvas_w, canvas_h, conf
                                )
                            )
                            if on_progress is not None:
                                elapsed = max(1e-4, time.monotonic() - t_wall0)
                                on_progress(
                                    TrackProgress(
                                        stage="tracking",
                                        completed_steps=min(completed_steps, total_steps),
                                        total_steps=total_steps,
                                        fraction=min(0.99, completed_steps / float(total_steps)),
                                        fps=completed_steps / elapsed,
                                        direction="backward",
                                    )
                                )
                    finally:
                        chunk_frames.clear()
                    if lost_reverse:
                        break

        all_samples = list(reversed(bwd_samples_desc)) + [anchor_sample] + fwd_samples
        if on_progress is not None:
            elapsed = max(1e-4, time.monotonic() - t_wall0)
            on_progress(
                TrackProgress(
                    stage="done",
                    completed_steps=total_steps,
                    total_steps=total_steps,
                    fraction=1.0,
                    fps=max(1, len(all_samples)) / elapsed,
                    direction="done",
                )
            )
        return all_samples


def _extract_hand_anchor_xy(det: HandDetection, anchor: HandAnchor) -> tuple[float, float]:
    lm = det.landmarks_21
    if anchor is HandAnchor.WRIST:
        return float(lm[0, 0]), float(lm[0, 1])
    if anchor is HandAnchor.INDEX_TIP:
        return float(lm[8, 0]), float(lm[8, 1])
    if anchor is HandAnchor.PINCH_POINT:
        return float(0.5 * (lm[4, 0] + lm[8, 0])), float(0.5 * (lm[4, 1] + lm[8, 1]))
    palm = lm[[0, 5, 9, 13, 17]].mean(axis=0)
    return float(palm[0]), float(palm[1])


def _palm_center_xy(det: HandDetection) -> tuple[float, float]:
    palm = det.landmarks_21[[0, 5, 9, 13, 17]].mean(axis=0)
    return float(palm[0]), float(palm[1])


class HandLandmarkTrackerEngine:
    """Local 21-keypoint MediaPipe ONNX hand & fingertip tracker operating on upright frames."""

    def __init__(
        self,
        *,
        hand_detector: HandDetector | None = None,
        hand_side: HandSide | str = HandSide.AUTO,
        hand_anchor: HandAnchor | str = HandAnchor.INDEX_TIP,
        max_proxy_height: int = MAX_PREVIEW_HEIGHT,
        min_confidence: float = 0.5,
    ) -> None:
        self._hand_detector = hand_detector
        self._hand_side = HandSide(hand_side)
        self._hand_anchor = HandAnchor(hand_anchor)
        self._max_proxy_height = max(64, int(max_proxy_height))
        self._min_confidence = min(1.0, max(0.0, float(min_confidence)))

    def _choose_next_det(
        self,
        cand_list: list[HandDetection],
        tl_t: float,
        last_palm: tuple[float, float],
        last_time: float,
        seed_side: str,
    ) -> HandDetection:
        dt_gap = abs(tl_t - last_time)

        def _cost(det: HandDetection) -> float:
            px, py = _palm_center_xy(det)
            dist = math.hypot(px - last_palm[0], py - last_palm[1])
            same_side = (self._hand_side is not HandSide.AUTO) or (det.handedness == seed_side)
            if dt_gap <= 0.35:
                side_pen = 0.0 if same_side else 180.0
                return dist + side_pen - 20.0 * det.score
            side_pen = 0.0 if same_side else 120.0
            return 0.25 * dist + side_pen - 40.0 * det.score

        return min(cand_list, key=_cost)

    def track_clip(
        self,
        clip: Clip,
        selection: TrackSelection,
        canvas_size: tuple[int, int],
        *,
        media_info: MediaInfo | None = None,
        bidirectional: bool = True,
        sample_fps: float = 15.0,
        on_progress: Callable[[TrackProgress], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[TrackSample]:
        """Track a 21-keypoint hand anchor across clip with anchor-outward identity linking."""
        if cancel_event is not None and cancel_event.is_set():
            raise TrackingCancelledError("Hand tracking cancelled")

        src_path = Path(clip.source_path)
        if not src_path.is_file():
            raise FileNotFoundError(f"Reference clip media does not exist: {src_path}")

        canvas_w = max(1, int(canvas_size[0]))
        canvas_h = max(1, int(canvas_size[1]))
        is_image = (
            bool(media_info.is_image)
            if media_info is not None
            else (src_path.suffix.lower() in IMAGE_EXTENSIONS)
        )
        rotation = media_info.rotation if media_info is not None else None

        eff_fps = max(1.0, float(sample_fps))
        dt = 1.0 / eff_fps
        anchor_t = min(clip.timeline_end, max(clip.timeline_start, float(selection.anchor_time)))

        raw_times: list[float] = [anchor_t]
        if bidirectional:
            raw_times.append(clip.timeline_start)
            cur_t = clip.timeline_start + dt
            while cur_t < clip.timeline_end - 1e-5:
                raw_times.append(cur_t)
                cur_t += dt
            raw_times.append(clip.timeline_end)
        else:
            cur_t = anchor_t + dt
            while cur_t < clip.timeline_end - 1e-5:
                raw_times.append(cur_t)
                cur_t += dt
            if clip.timeline_end > anchor_t + 1e-4:
                raw_times.append(clip.timeline_end)

        raw_times.sort()
        times_asc: list[float] = []
        for t in raw_times:
            if times_asc and abs(t - times_asc[-1]) <= 1e-4:
                if abs(t - anchor_t) < abs(times_asc[-1] - anchor_t):
                    times_asc[-1] = t
            else:
                times_asc.append(t)

        total_steps = max(1, len(times_asc))
        t_wall0 = time.monotonic()

        detector = self._hand_detector if self._hand_detector is not None else OnnxHandDetector()
        detector.reset()

        frame_detections: list[tuple[float, list[HandDetection]]] = []
        fw = 1
        fh = 1

        if is_image:
            still_bgr = _decode_upright_still_bgr(
                src_path,
                max_height=self._max_proxy_height,
                rotation=rotation,
            )
            fh, fw = still_bgr.shape[:2]
            still_rgb = np.ascontiguousarray(still_bgr[..., ::-1])
            still_dets = detector.detect(still_rgb)
            for idx, tl_t in enumerate(times_asc):
                if cancel_event is not None and cancel_event.is_set():
                    raise TrackingCancelledError("Hand tracking cancelled")
                frame_detections.append((tl_t, list(still_dets)))
                if on_progress is not None:
                    elapsed = max(1e-4, time.monotonic() - t_wall0)
                    on_progress(
                        TrackProgress(
                            stage="tracking",
                            completed_steps=idx + 1,
                            total_steps=total_steps,
                            fraction=min(0.95, (idx + 1) / float(total_steps)),
                            fps=(idx + 1) / elapsed,
                            direction="forward",
                        )
                    )
        else:
            pairs = [
                (tl_t, OpenCvTrackerEngine._timeline_to_source_time(clip, tl_t, is_image=False))
                for tl_t in times_asc
            ]
            for idx, (tl_t, frame_bgr) in enumerate(
                _iter_sampled_bgr_frames(
                    src_path,
                    pairs,
                    is_image=False,
                    rotation=rotation,
                    max_height=self._max_proxy_height,
                    cancel_event=cancel_event,
                )
            ):
                if cancel_event is not None and cancel_event.is_set():
                    raise TrackingCancelledError("Hand tracking cancelled")
                fh, fw = frame_bgr.shape[:2]
                rgb = np.ascontiguousarray(frame_bgr[..., ::-1])
                dets = detector.detect(rgb)
                frame_detections.append((tl_t, list(dets)))
                if on_progress is not None:
                    elapsed = max(1e-4, time.monotonic() - t_wall0)
                    on_progress(
                        TrackProgress(
                            stage="tracking",
                            completed_steps=idx + 1,
                            total_steps=total_steps,
                            fraction=min(0.95, (idx + 1) / float(total_steps)),
                            fps=(idx + 1) / elapsed,
                            direction="forward",
                        )
                    )

        filtered: list[list[HandDetection]] = []
        for _tl_t, dets in frame_detections:
            cands = [
                d
                for d in dets
                if d.score >= self._min_confidence
                and (
                    self._hand_side is HandSide.AUTO
                    or d.handedness == self._hand_side.value
                )
            ]
            filtered.append(cands)

        non_empty_indices = [i for i, c in enumerate(filtered) if c]
        if not non_empty_indices:
            if on_progress is not None:
                elapsed = max(1e-4, time.monotonic() - t_wall0)
                on_progress(
                    TrackProgress(
                        stage="done",
                        completed_steps=total_steps,
                        total_steps=total_steps,
                        fraction=1.0,
                        fps=total_steps / elapsed,
                        direction="done",
                    )
                )
            return []

        anchor_idx = min(
            range(len(frame_detections)),
            key=lambda i: abs(frame_detections[i][0] - anchor_t),
        )
        if filtered[anchor_idx]:
            seed_idx = anchor_idx
        else:
            seed_idx = min(
                non_empty_indices,
                key=lambda i: abs(frame_detections[i][0] - anchor_t),
            )

        seed_t = frame_detections[seed_idx][0]
        seed_cands = filtered[seed_idx]
        if selection.has_pick_point:
            seed_tf = evaluate_clip_transform(clip, seed_t)
            seed_pl = compute_layer_placement(
                fw, fh, canvas_w, canvas_h, seed_tf, fit_to_canvas=True
            )
            fx = ((float(selection.canvas_x) / float(canvas_w)) - seed_pl.u0) / max(
                1e-6, seed_pl.u_size
            ) * float(fw)
            fy = ((float(selection.canvas_y) / float(canvas_h)) - seed_pl.v0) / max(
                1e-6, seed_pl.v_size
            ) * float(fh)

            def _pick_cost(det: HandDetection) -> float:
                ax, ay = _extract_hand_anchor_xy(det, self._hand_anchor)
                px, py = _palm_center_xy(det)
                return min(math.hypot(ax - fx, ay - fy), math.hypot(px - fx, py - fy)) - 2.0 * det.score

            seed_det = min(seed_cands, key=_pick_cost)
        else:
            seed_det = max(seed_cands, key=lambda d: d.score)

        seed_side = seed_det.handedness
        seed_palm = _palm_center_xy(seed_det)
        linked: dict[int, HandDetection] = {seed_idx: seed_det}

        # Link forward outward from seed_idx
        last_palm = seed_palm
        last_time = seed_t
        for i in range(seed_idx + 1, len(frame_detections)):
            cands = filtered[i]
            if not cands:
                continue
            tl_t = frame_detections[i][0]
            chosen = self._choose_next_det(cands, tl_t, last_palm, last_time, seed_side)
            linked[i] = chosen
            last_palm = _palm_center_xy(chosen)
            last_time = tl_t

        # Link backward outward from seed_idx
        last_palm = seed_palm
        last_time = seed_t
        for i in range(seed_idx - 1, -1, -1):
            cands = filtered[i]
            if not cands:
                continue
            tl_t = frame_detections[i][0]
            chosen = self._choose_next_det(cands, tl_t, last_palm, last_time, seed_side)
            linked[i] = chosen
            last_palm = _palm_center_xy(chosen)
            last_time = tl_t

        samples: list[TrackSample] = []
        for i in sorted(linked):
            tl_t = frame_detections[i][0]
            det = linked[i]
            ax, ay = _extract_hand_anchor_xy(det, self._hand_anchor)
            palm_len = max(4.0, float(np.linalg.norm(det.landmarks_21[9] - det.landmarks_21[0])))
            box = (ax - palm_len, ay - palm_len, palm_len * 2.0, palm_len * 2.0)
            samples.append(
                OpenCvTrackerEngine._project_box_to_sample(
                    clip, tl_t, box, fw, fh, canvas_w, canvas_h, det.score
                )
            )

        if on_progress is not None:
            elapsed = max(1e-4, time.monotonic() - t_wall0)
            on_progress(
                TrackProgress(
                    stage="done",
                    completed_steps=total_steps,
                    total_steps=total_steps,
                    fraction=1.0,
                    fps=max(1, len(samples)) / elapsed,
                    direction="done",
                )
            )
        return samples
