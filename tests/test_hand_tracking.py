"""Unit tests for Milestone 7 hand mask rasterizer, hand-enhanced cutout, and hand tracking."""

from __future__ import annotations

import struct
import subprocess
import threading
from pathlib import Path

import av
import numpy as np
import pytest

from layercut.ai import (
    HandDetection,
    HandDetector,
    HandLandmarkTrackerEngine,
    ObjectTrackerEngine,
    RvmOnnxMatteEngine,
    TrackProgress,
    TrackSelection,
    TrackingCancelledError,
    rasterize_hand_mask,
)
from layercut.core.editing import apply_tracked_path_to_callout
from layercut.core.media_probe import probe_media
from layercut.core.models import (
    CanvasCallout,
    Clip,
    CutoutMode,
    HandAnchor,
    HandSide,
    Project,
    evaluate_callout_state,
)
from layercut.paths import find_ffmpeg, subprocess_creationflags


def _build_local_mini_rvm_onnx() -> bytes:
    """Build a valid tiny ONNX graph matching RVM's 6-input/6-output signature via raw protobuf."""
    def _varint(n: int) -> bytes:
        out = bytearray()
        val = int(n)
        while True:
            b = val & 0x7F
            val >>= 7
            out.append(b | 0x80 if val else b)
            if not val:
                break
        return bytes(out)

    def _len(fn: int, data: bytes) -> bytes:
        return _varint((fn << 3) | 2) + _varint(len(data)) + data

    def _vf(fn: int, val: int) -> bytes:
        return _varint((fn << 3) | 0) + _varint(val)

    def _s(fn: int, text: str) -> bytes:
        return _len(fn, text.encode("utf-8"))

    def _vi(name: str, dims: list[int | str]) -> bytes:
        dm = b"".join(_len(1, _vf(1, d) if isinstance(d, int) else _s(2, d)) for d in dims)
        return _s(1, name) + _len(2, _len(1, _vf(1, 1) + _len(2, dm)))

    def _node(op: str, ins: list[str], outs: list[str]) -> bytes:
        return b"".join(_s(1, i) for i in ins) + b"".join(_s(2, o) for o in outs) + _s(4, op)

    raw = struct.pack("<3f", 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    weight = b"".join(_vf(1, d) for d in [1, 3, 1, 1]) + _vf(2, 1) + _s(8, "w_mean") + _len(9, raw)
    inputs = [_vi("src", [1, 3, "H", "W"])] + [_vi(f"r{i}i", [1, 1, "HR", "WR"]) for i in range(1, 5)] + [_vi("downsample_ratio", [1])]
    outputs = [_vi("fgr", [1, 3, "H", "W"]), _vi("pha", [1, 1, "H", "W"])] + [_vi(f"r{i}o", [1, 1, "HR", "WR"]) for i in range(1, 5)]
    nodes = [_node("Identity", ["src"], ["fgr"]), _node("Conv", ["src", "w_mean"], ["pha"])] + [_node("Identity", [f"r{i}i"], [f"r{i}o"]) for i in range(1, 5)]
    graph = b"".join(_len(1, n) for n in nodes) + _s(2, "mini_rvm") + _len(5, weight) + b"".join(_len(11, i) for i in inputs) + b"".join(_len(12, o) for o in outputs)
    return _vf(1, 8) + _len(8, _vf(2, 13)) + _len(7, graph)


def _make_hand_landmarks(
    cx: float,
    cy: float,
    scale: float = 1.0,
) -> np.ndarray:
    """Build realistic 21 hand landmarks (palm + 5 spread fingers) centered near (cx, cy)."""
    # Relative coordinates in pixels for scale=1.0 (palm_scale ~ 90 px)
    rel = np.array(
        [
            [0.0, 50.0],    # 0: wrist
            [-26.0, 34.0],  # 1: thumb CMC
            [-46.0, 12.0],  # 2: thumb MCP
            [-64.0, -8.0],  # 3: thumb IP
            [-80.0, -24.0], # 4: thumb TIP
            [-32.0, -28.0], # 5: index MCP
            [-42.0, -64.0], # 6: index PIP
            [-48.0, -92.0], # 7: index DIP
            [-54.0, -118.0],# 8: index TIP
            [-8.0, -36.0],  # 9: middle MCP (dist from wrist ~ 86.4)
            [-8.0, -76.0],  # 10: middle PIP
            [-8.0, -108.0], # 11: middle DIP
            [-8.0, -134.0], # 12: middle TIP
            [16.0, -30.0],  # 13: ring MCP
            [24.0, -68.0],  # 14: ring PIP
            [30.0, -96.0],  # 15: ring DIP
            [34.0, -120.0], # 16: ring TIP
            [38.0, -16.0],  # 17: pinky MCP
            [52.0, -44.0],  # 18: pinky PIP
            [62.0, -66.0],  # 19: pinky DIP
            [70.0, -86.0],  # 20: pinky TIP
        ],
        dtype=np.float32,
    )
    pts = rel * float(scale) + np.array([[cx, cy]], dtype=np.float32)
    return pts


def _paint_hand_rgb(frame_rgb: np.ndarray, lm: np.ndarray) -> None:
    """Paint warm skin tone onto frame_rgb matching lm over contrasting blue background."""
    import cv2

    skin = (215, 165, 130)  # RGB
    palm = lm[[0, 1, 2, 5, 9, 13, 17]].astype(np.int32)
    cv2.fillConvexPoly(frame_rgb, palm, skin, cv2.LINE_AA)
    chains = (
        (0, 1, 2, 3, 4),
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20),
    )
    for ch in chains:
        for a, b in zip(ch[:-1], ch[1:]):
            p0 = (int(round(float(lm[a, 0]))), int(round(float(lm[a, 1]))))
            p1 = (int(round(float(lm[b, 0]))), int(round(float(lm[b, 1]))))
            cv2.line(frame_rgb, p0, p1, skin, 18, cv2.LINE_AA)


def test_rasterize_hand_mask_capsules_inter_finger_gaps_and_empty_frame() -> None:
    # Contrasting deep-blue background
    frame = np.full((360, 480, 3), (20, 45, 180), dtype=np.uint8)

    # Safeguard #4: zero detections -> all-zero uint8 mask
    empty_mask = rasterize_hand_mask(frame, [], refine_with_skin_tone=True)
    assert empty_mask.shape == (360, 480)
    assert empty_mask.dtype == np.uint8
    assert int(empty_mask.max()) == 0

    lm = _make_hand_landmarks(240.0, 210.0, scale=1.0)
    _paint_hand_rgb(frame, lm)
    det = HandDetection(
        landmarks_21=lm,
        handedness="right",
        score=0.95,
        bbox=(float(lm[:, 0].min()), float(lm[:, 1].min()), float(lm[:, 0].max()), float(lm[:, 1].max())),
    )

    mask = rasterize_hand_mask(frame, [det], refine_with_skin_tone=True)
    assert mask.shape == (360, 480)
    assert mask.dtype == np.uint8

    # Palm center and all 5 fingertips must have strong alpha (> 180)
    palm_c = lm[[0, 5, 9, 13, 17]].mean(axis=0)
    assert int(mask[int(round(palm_c[1])), int(round(palm_c[0]))]) > 200
    for tip_idx in (4, 8, 12, 16, 20):
        tx = int(round(float(lm[tip_idx, 0])))
        ty = int(round(float(lm[tip_idx, 1])))
        assert int(mask[ty, tx]) > 180, f"Fingertip {tip_idx} alpha too low"

    # Inter-finger V-gap between spread index (lm 7..8) and middle (lm 11..12) must remain clean/transparent
    gap_pt = 0.5 * (lm[7] + lm[11])
    gx = int(round(float(gap_pt[0])))
    gy = int(round(float(gap_pt[1])))
    assert int(mask[gy, gx]) < 30


def test_matte_engine_body_plus_hands_and_hands_only_modes(
    tmp_path: Path,
    make_color_clip,
    make_png_image,
) -> None:
    pytest.importorskip("onnxruntime")

    # Build a dark clip where RVM's brightness-based mock outputs ~0 alpha in the left hand region,
    # while a bright patch sits on the right side (body).
    vid_path = make_color_clip("dark_hand.mp4", "#000000", duration=0.4, width=320, height=180)
    still_path = make_png_image("dark_still.png", "#000000", width=320, height=180)

    lm = _make_hand_landmarks(90.0, 120.0, scale=0.65)
    det = HandDetection(
        landmarks_21=lm,
        handedness="left",
        score=0.92,
        bbox=(float(lm[:, 0].min()), float(lm[:, 1].min()), float(lm[:, 0].max()), float(lm[:, 1].max())),
    )

    class _MockHandDetector:
        def __init__(self, return_hand: bool = True) -> None:
            self.return_hand = return_hand
            self.resets = 0

        @property
        def active_provider_label(self) -> str:
            return "GPU (DirectML)"

        def reset(self) -> None:
            self.resets += 1

        def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
            del frame_rgb
            return [det] if self.return_hand else []

    assert isinstance(_MockHandDetector(), HandDetector)

    # 1) BODY_PLUS_HANDS recovers the hand region even though RVM outputs 0 on black video.
    rvm_path = tmp_path / "mini_rvm.onnx"
    rvm_path.write_bytes(_build_local_mini_rvm_onnx())
    engine = RvmOnnxMatteEngine(model_path=rvm_path, prefer_directml=False)

    bph_out = tmp_path / "bph_matte.mp4"
    engine.generate_matte(
        vid_path,
        bph_out,
        cutout_mode=CutoutMode.BODY_PLUS_HANDS,
        hand_detector=_MockHandDetector(return_hand=True),
    )
    assert bph_out.is_file()
    with av.open(str(bph_out)) as mc:
        frames = [f.to_ndarray(format="gray") for f in mc.decode(video=0)]
    assert len(frames) >= 10
    palm_c = lm[[0, 5, 9, 13, 17]].mean(axis=0)
    assert int(frames[0][int(round(palm_c[1])), int(round(palm_c[0]))]) > 200

    # 2) HANDS_ONLY skips RVM completely (works with missing/nonexistent RVM path!) on both MP4 and PNG.
    hands_only_engine = RvmOnnxMatteEngine(
        model_path=tmp_path / "does_not_exist_rvm.onnx",
        prefer_directml=True,
    )
    ho_mp4 = tmp_path / "hands_only.mp4"
    hands_only_engine.generate_matte(
        vid_path,
        ho_mp4,
        cutout_mode=CutoutMode.HANDS_ONLY,
        hand_detector=_MockHandDetector(return_hand=True),
    )
    assert ho_mp4.is_file()
    assert hands_only_engine.active_provider_label == "GPU (DirectML)"
    with av.open(str(ho_mp4)) as mc:
        ho_frame = next(mc.decode(video=0)).to_ndarray(format="gray")
    assert int(ho_frame[int(round(palm_c[1])), int(round(palm_c[0]))]) > 200
    assert int(ho_frame[10, 300]) == 0

    # Still PNG with zero hands -> all-zero lossless PNG
    ho_png = tmp_path / "hands_only_empty.png"
    hands_only_engine.generate_matte(
        still_path,
        ho_png,
        cutout_mode=CutoutMode.HANDS_ONLY,
        hand_detector=_MockHandDetector(return_hand=False),
    )
    assert ho_png.is_file()
    with av.open(str(ho_png)) as sc:
        still_gray = next(sc.decode(video=0)).to_ndarray(format="gray")
    assert still_gray.shape == (180, 320)
    assert int(still_gray.max()) == 0


def test_hand_landmark_tracker_anchors_crossing_hands_occlusion_scale_and_9x16(
    tmp_path: Path,
    make_color_clip,
) -> None:
    vid = make_color_clip("canvas.mp4", "#112233", duration=2.0, width=640, height=360, fps=30)
    info = probe_media(vid)
    clip = Clip(source_path=str(vid), timeline_start=0.0, duration=2.0)

    # Sequence of synthetic frames with crossing Left & Right hands, plus occlusion gap in middle!
    # Frame indices correspond to sample_fps=10.0 -> 21 samples (0.0, 0.1, ..., 2.0).
    class _CrossingHandDetector:
        def __init__(self, *, empty: bool = False) -> None:
            self.idx = 0
            self.empty = empty

        @property
        def active_provider_label(self) -> str:
            return "GPU (DirectML)"

        def reset(self) -> None:
            self.idx = 0

        def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
            del frame_rgb
            i = self.idx
            self.idx += 1
            if self.empty:
                return []
            # Simulate temporary hand exit/occlusion at i in (10, 11)
            if i in (10, 11):
                return []
            # Right hand moves left-to-right: x = 120 + 20 * i, y = 200; grows from 0.8x to 1.6x
            t_norm = i / 20.0
            rx = 120.0 + 400.0 * t_norm
            ry = 200.0
            r_scale = 0.8 + 0.8 * t_norm
            lm_r = _make_hand_landmarks(rx, ry, scale=r_scale)
            det_r = HandDetection(
                landmarks_21=lm_r,
                handedness="right",
                score=0.92,
                bbox=(float(lm_r[:, 0].min()), float(lm_r[:, 1].min()), float(lm_r[:, 0].max()), float(lm_r[:, 1].max())),
            )
            # Left hand crosses right-to-left: x = 520 - 400 * t_norm, y = 200
            lx = 520.0 - 400.0 * t_norm
            ly = 200.0
            lm_l = _make_hand_landmarks(lx, ly, scale=1.0)
            det_l = HandDetection(
                landmarks_21=lm_l,
                handedness="left",
                score=0.90,
                bbox=(float(lm_l[:, 0].min()), float(lm_l[:, 1].min()), float(lm_l[:, 0].max()), float(lm_l[:, 1].max())),
            )
            return [det_r, det_l]

    # 1) Safeguard #4: zero hands detected -> returns [] cleanly
    empty_engine = HandLandmarkTrackerEngine(hand_detector=_CrossingHandDetector(empty=True))
    assert isinstance(empty_engine, ObjectTrackerEngine)
    assert empty_engine.track_clip(
        clip,
        TrackSelection(anchor_time=0.0, canvas_x=640.0, canvas_y=360.0, has_pick_point=False),
        (1280, 720),
        media_info=info,
        sample_fps=10.0,
    ) == []

    # 2) Safeguard #1: Anchor-outward identity linking at anchor_time=0.8s (near crossing point!)
    # Clicking near Right hand's index fingertip at t=0.8s (rx = 120 + 400*0.4 = 280)
    lm_r_08 = _make_hand_landmarks(280.0, 200.0, scale=0.8 + 0.8 * 0.4)
    pick_x = float(lm_r_08[8, 0]) * 2.0  # 640x360 -> 1280x720 canvas is 2x
    pick_y = float(lm_r_08[8, 1]) * 2.0

    prog_events: list[TrackProgress] = []
    engine_auto = HandLandmarkTrackerEngine(
        hand_detector=_CrossingHandDetector(),
        hand_side=HandSide.AUTO,
        hand_anchor=HandAnchor.INDEX_TIP,
    )
    samples = engine_auto.track_clip(
        clip,
        TrackSelection(anchor_time=0.8, canvas_x=pick_x, canvas_y=pick_y, has_pick_point=True),
        (1280, 720),
        media_info=info,
        bidirectional=True,
        sample_fps=10.0,
        on_progress=prog_events.append,
    )
    assert prog_events and prog_events[-1].fraction == pytest.approx(1.0)
    # 21 frames minus 2 occluded frames = 19 valid samples; never jumps to (0, 0)
    assert len(samples) == 19
    assert all(s.canvas_x > 50.0 and s.canvas_y > 10.0 for s in samples)
    # Right hand moved monotonically left-to-right both before and after occlusion gap
    assert samples[0].canvas_x < samples[8].canvas_x < samples[-1].canvas_x
    lm_r_start = _make_hand_landmarks(120.0, 200.0, scale=0.8)
    lm_r_end = _make_hand_landmarks(520.0, 200.0, scale=1.6)
    assert samples[0].canvas_x == pytest.approx(float(lm_r_start[8, 0]) * 2.0, abs=4.0)
    assert samples[-1].canvas_x == pytest.approx(float(lm_r_end[8, 0]) * 2.0, abs=4.0)

    # 3) Scale tracking through apply_tracked_path_to_callout doubles callout scale from 0.8x -> 1.6x
    callout = CanvasCallout(timeline_start=0.0, duration=2.0, scale=1.0)
    apply_tracked_path_to_callout(callout, samples, anchor_time=0.0, track_scale=True, smooth_window=1)
    proj = Project(callouts=[callout])
    st0 = evaluate_callout_state(callout, proj, 0.0)
    st2 = evaluate_callout_state(callout, proj, 2.0)
    assert st0 is not None and st2 is not None
    assert st2.scale / st0.scale == pytest.approx(2.0, abs=0.1)

    # 4) Left hand filter + PINCH_POINT / PALM_CENTER / WRIST anchors
    for anchor, lm_fn in (
        (HandAnchor.WRIST, lambda lm: lm[0]),
        (HandAnchor.PINCH_POINT, lambda lm: 0.5 * (lm[4] + lm[8])),
        (HandAnchor.PALM_CENTER, lambda lm: lm[[0, 5, 9, 13, 17]].mean(axis=0)),
    ):
        eng_l = HandLandmarkTrackerEngine(
            hand_detector=_CrossingHandDetector(),
            hand_side=HandSide.LEFT,
            hand_anchor=anchor,
        )
        left_samples = eng_l.track_clip(
            clip,
            TrackSelection(anchor_time=0.0, canvas_x=0.0, canvas_y=0.0, has_pick_point=False),
            (1280, 720),
            media_info=info,
            bidirectional=False,
            sample_fps=10.0,
        )
        lm_l0 = _make_hand_landmarks(520.0, 200.0, scale=1.0)
        exp_xy = lm_fn(lm_l0) * 2.0
        assert left_samples[0].canvas_x == pytest.approx(float(exp_xy[0]), abs=4.0)
        assert left_samples[0].canvas_y == pytest.approx(float(exp_xy[1]), abs=4.0)
        assert left_samples[-1].canvas_x < left_samples[0].canvas_x

    # 5) 9:16 rotated clip (-90 displaymatrix) projects upright proxy coords into 720x1280 canvas
    raw_rot = tmp_path / "raw_rot.mp4"
    rot_9x16 = tmp_path / "rot_9x16.mp4"
    ffmpeg = find_ffmpeg()
    subprocess.run(
        [
            str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=#223344:s=640x360:r=30:d=0.5",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(raw_rot),
        ],
        check=True,
        capture_output=True,
        creationflags=subprocess_creationflags(),
    )
    subprocess.run(
        [
            str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
            "-display_rotation:v:0", "-90", "-i", str(raw_rot), "-c", "copy", str(rot_9x16),
        ],
        check=True,
        capture_output=True,
        creationflags=subprocess_creationflags(),
    )
    rot_info = probe_media(rot_9x16)
    assert (rot_info.width, rot_info.height) == (360, 640)

    class _StaticUprightDetector:
        @property
        def active_provider_label(self) -> str:
            return "CPU"

        def reset(self) -> None:
            pass

        def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
            assert frame_rgb.shape[:2] == (640, 360)
            lm_u = _make_hand_landmarks(180.0, 320.0, scale=0.8)
            return [HandDetection(lm_u, "right", 0.95, (100.0, 200.0, 260.0, 400.0))]

    rot_eng = HandLandmarkTrackerEngine(
        hand_detector=_StaticUprightDetector(),
        hand_anchor=HandAnchor.WRIST,
    )
    rot_samples = rot_eng.track_clip(
        Clip(source_path=str(rot_9x16), timeline_start=0.0, duration=0.5),
        TrackSelection(anchor_time=0.0, canvas_x=360.0, canvas_y=640.0, has_pick_point=False),
        (720, 1280),
        media_info=rot_info,
        bidirectional=False,
        sample_fps=10.0,
    )
    lm_u = _make_hand_landmarks(180.0, 320.0, scale=0.8)
    assert rot_samples[0].canvas_x == pytest.approx(float(lm_u[0, 0]) * 2.0, abs=2.0)
    assert rot_samples[0].canvas_y == pytest.approx(float(lm_u[0, 1]) * 2.0, abs=2.0)

    # 6) Cancellation stops cleanly
    cancel_ev = threading.Event()
    cancel_ev.set()
    with pytest.raises(TrackingCancelledError):
        rot_eng.track_clip(
            Clip(source_path=str(rot_9x16), timeline_start=0.0, duration=0.5),
            TrackSelection(anchor_time=0.0, canvas_x=360.0, canvas_y=640.0, has_pick_point=False),
            (720, 1280),
            media_info=rot_info,
            cancel_event=cancel_ev,
        )
