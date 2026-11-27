"""Pure-ONNX 21-keypoint MediaPipe Hand detector and anatomical hand mask rasterizer."""

from __future__ import annotations

import math
import threading
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from layercut.ai.model_manager import (
    AiError,
    AiRuntimeUnavailableError,
    append_ai_cutout_log,
    resolve_handpose_model_path,
    resolve_palm_model_path,
)

_PALM_INPUT_SIZE = 192
_HANDPOSE_INPUT_SIZE = 224

_FINGER_CHAINS: tuple[tuple[tuple[int, int, float, float], ...], ...] = (
    # Thumb: CMC -> MCP -> IP -> TIP
    ((0, 1, 0.21, 0.19), (1, 2, 0.19, 0.16), (2, 3, 0.16, 0.135), (3, 4, 0.135, 0.115)),
    # Index: MCP -> PIP -> DIP -> TIP
    ((5, 6, 0.15, 0.13), (6, 7, 0.13, 0.115), (7, 8, 0.115, 0.10)),
    # Middle: MCP -> PIP -> DIP -> TIP
    ((9, 10, 0.155, 0.135), (10, 11, 0.135, 0.12), (11, 12, 0.12, 0.105)),
    # Ring: MCP -> PIP -> DIP -> TIP
    ((13, 14, 0.145, 0.125), (14, 15, 0.125, 0.11), (15, 16, 0.11, 0.095)),
    # Pinky: MCP -> PIP -> DIP -> TIP
    ((17, 18, 0.13, 0.115), (18, 19, 0.115, 0.10), (19, 20, 0.10, 0.088)),
)


def _import_ort() -> Any:
    """Lazy-import onnxruntime so core/render/UI stay decoupled when AI extras are absent."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise AiRuntimeUnavailableError(
            "Hand recognition requires onnxruntime-directml. Install with: uv sync --extra ai"
        ) from exc
    return ort


def _import_cv2() -> Any:
    """Lazy-import cv2 so core/render/UI stay decoupled at module import time."""
    try:
        import cv2
    except ImportError as exc:
        raise AiRuntimeUnavailableError(
            "Hand recognition requires opencv-contrib-python-headless. "
            "Install with: uv sync --extra ai"
        ) from exc
    return cv2


@dataclass(frozen=True)
class HandDetection:
    """Single detected 21-keypoint hand in upright frame pixel coordinates."""

    landmarks_21: np.ndarray
    handedness: str
    score: float
    bbox: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        arr = np.asarray(self.landmarks_21, dtype=np.float32)
        if arr.ndim == 2 and arr.shape == (21, 3):
            arr = arr[:, :2]
        if arr.shape != (21, 2):
            raise ValueError(
                f"HandDetection.landmarks_21 must have shape (21, 2), got {arr.shape}"
            )
        object.__setattr__(self, "landmarks_21", np.ascontiguousarray(arr, dtype=np.float32))
        side = str(self.handedness).strip().lower()
        if side not in ("left", "right"):
            raise ValueError(f"HandDetection.handedness must be 'left' or 'right', got {side!r}")
        object.__setattr__(self, "handedness", side)
        object.__setattr__(self, "score", min(1.0, max(0.0, float(self.score))))
        if len(self.bbox) != 4:
            raise ValueError(f"HandDetection.bbox must have 4 elements, got {len(self.bbox)}")
        bx0, by0, bx1, by1 = (float(v) for v in self.bbox)
        object.__setattr__(self, "bbox", (bx0, by0, bx1, by1))


@runtime_checkable
class HandDetector(Protocol):
    """Protocol for pure-ONNX or deterministic mock 21-keypoint hand detectors."""

    @property
    def active_provider_label(self) -> str: ...

    def reset(self) -> None: ...

    def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]: ...


def _build_palm_ssd_anchors() -> np.ndarray:
    """Generate the 2,016 MediaPipe Palm Detection SSD anchor centers in normalized [0, 1]."""
    g24_y, g24_x = np.meshgrid(
        (np.arange(24, dtype=np.float32) + 0.5) / 24.0,
        (np.arange(24, dtype=np.float32) + 0.5) / 24.0,
        indexing="ij",
    )
    a24 = np.repeat(np.stack([g24_x.ravel(), g24_y.ravel()], axis=1), 2, axis=0)

    g12_y, g12_x = np.meshgrid(
        (np.arange(12, dtype=np.float32) + 0.5) / 12.0,
        (np.arange(12, dtype=np.float32) + 0.5) / 12.0,
        indexing="ij",
    )
    a12 = np.repeat(np.stack([g12_x.ravel(), g12_y.ravel()], axis=1), 6, axis=0)
    return np.concatenate([a24, a12], axis=0)


def _box_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def _nms_xyxy(
    boxes: np.ndarray,
    scores: np.ndarray,
    score_threshold: float,
    iou_threshold: float,
    top_k: int = 5000,
) -> list[int]:
    """Pure-NumPy greedy IoU non-maximum suppression over [x1, y1, x2, y2] boxes."""
    valid = np.where(scores >= score_threshold)[0]
    if valid.size == 0:
        return []
    order = valid[np.argsort(-scores[valid])]
    if top_k > 0 and order.size > top_k:
        order = order[:top_k]

    kept: list[int] = []
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    while order.size > 0:
        idx = int(order[0])
        kept.append(idx)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[idx, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[idx, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[idx, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[idx, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        denom = areas[idx] + areas[rest] - inter
        iou = np.where(denom > 1e-6, inter / np.maximum(denom, 1e-6), 0.0)
        order = rest[iou <= iou_threshold]
    return kept


class OnnxHandDetector:
    """Two-stage MediaPipe Palm + 21-Keypoint Hand Landmark detector over ONNX DirectML/CPU."""

    def __init__(
        self,
        palm_model_path: str | Path | None = None,
        handpose_model_path: str | Path | None = None,
        *,
        prefer_directml: bool = True,
        palm_score_threshold: float = 0.45,
        palm_nms_threshold: float = 0.30,
        hand_conf_threshold: float = 0.50,
        max_hands: int = 2,
        redetect_interval: int = 5,
    ) -> None:
        self._palm_model_path = Path(palm_model_path) if palm_model_path is not None else None
        self._handpose_model_path = (
            Path(handpose_model_path) if handpose_model_path is not None else None
        )
        self._prefer_directml = bool(prefer_directml)
        self._palm_score_threshold = float(palm_score_threshold)
        self._palm_nms_threshold = float(palm_nms_threshold)
        self._hand_conf_threshold = float(hand_conf_threshold)
        self._max_hands = max(1, int(max_hands))
        self._redetect_interval = max(1, int(redetect_interval))

        self._palm_session: Any = None
        self._handpose_session: Any = None
        self._palm_input_name: str = "input_1"
        self._handpose_input_name: str = "input_1"
        self._provider_label: str = "GPU (DirectML)" if prefer_directml else "CPU"
        self._lock = threading.Lock()
        self._anchors = _build_palm_ssd_anchors()
        self._prev_detections: list[HandDetection] = []
        self._frame_count: int = 0

    @property
    def active_provider_label(self) -> str:
        return self._provider_label

    def reset(self) -> None:
        """Reset temporal ROI tracking state before starting a new video or clip."""
        self._prev_detections = []
        self._frame_count = 0

    def _create_session(self, model_file: Path, *, force_cpu: bool = False) -> Any:
        ort = _import_ort()
        if not model_file.is_file():
            raise FileNotFoundError(f"Hand ONNX model not found: {model_file}")

        sess_opts = ort.SessionOptions()
        sess_opts.enable_mem_pattern = False
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        available = ort.get_available_providers()
        if (
            self._prefer_directml
            and not force_cpu
            and "DmlExecutionProvider" in available
        ):
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        try:
            sess = ort.InferenceSession(
                str(model_file),
                sess_options=sess_opts,
                providers=providers,
            )
        except Exception:
            if providers == ["CPUExecutionProvider"]:
                raise
            append_ai_cutout_log(
                f"Hand ONNX DmlExecutionProvider InferenceSession failed ({model_file.name}); "
                f"falling back to CPU:\n{traceback.format_exc()}"
            )
            sess = ort.InferenceSession(
                str(model_file),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )

        active = sess.get_providers()
        if "DmlExecutionProvider" in active and not force_cpu:
            self._provider_label = "GPU (DirectML)"
        else:
            self._provider_label = "CPU"
        return sess

    def _ensure_sessions(self) -> tuple[Any, Any]:
        with self._lock:
            if self._palm_session is None:
                palm_file = (
                    self._palm_model_path
                    if self._palm_model_path is not None
                    else resolve_palm_model_path(ensure_dir=False)
                )
                self._palm_session = self._create_session(palm_file, force_cpu=False)
                self._palm_input_name = self._palm_session.get_inputs()[0].name
            if self._handpose_session is None:
                hp_file = (
                    self._handpose_model_path
                    if self._handpose_model_path is not None
                    else resolve_handpose_model_path(ensure_dir=False)
                )
                self._handpose_session = self._create_session(hp_file, force_cpu=False)
                self._handpose_input_name = self._handpose_session.get_inputs()[0].name
            return self._palm_session, self._handpose_session

    def _run_session(self, which: str, input_blob: np.ndarray) -> list[np.ndarray]:
        palm_sess, hp_sess = self._ensure_sessions()
        sess = palm_sess if which == "palm" else hp_sess
        in_name = self._palm_input_name if which == "palm" else self._handpose_input_name
        try:
            return sess.run(None, {in_name: input_blob})
        except Exception:
            if self._provider_label == "CPU":
                raise
            append_ai_cutout_log(
                f"Hand ONNX DmlExecutionProvider sess.run({which}) failed; falling back to CPU:\n"
                f"{traceback.format_exc()}"
            )
            with self._lock:
                palm_file = (
                    self._palm_model_path
                    if self._palm_model_path is not None
                    else resolve_palm_model_path(ensure_dir=False)
                )
                hp_file = (
                    self._handpose_model_path
                    if self._handpose_model_path is not None
                    else resolve_handpose_model_path(ensure_dir=False)
                )
                self._palm_session = self._create_session(palm_file, force_cpu=True)
                self._handpose_session = self._create_session(hp_file, force_cpu=True)
                self._palm_input_name = self._palm_session.get_inputs()[0].name
                self._handpose_input_name = self._handpose_session.get_inputs()[0].name
                sess = self._palm_session if which == "palm" else self._handpose_session
                in_name = self._palm_input_name if which == "palm" else self._handpose_input_name
            return sess.run(None, {in_name: input_blob})

    def _detect_palms(self, frame_rgb: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float]]:
        cv2 = _import_cv2()
        h, w = frame_rgb.shape[:2]
        if h <= 0 or w <= 0:
            return []

        ratio = min(_PALM_INPUT_SIZE / float(h), _PALM_INPUT_SIZE / float(w))
        new_h = max(1, min(_PALM_INPUT_SIZE, int(h * ratio)))
        new_w = max(1, min(_PALM_INPUT_SIZE, int(w * ratio)))
        interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=interp)

        pad_h = _PALM_INPUT_SIZE - new_h
        pad_w = _PALM_INPUT_SIZE - new_w
        left = pad_w // 2
        top = pad_h // 2
        right = pad_w - left
        bottom = pad_h - top
        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        blob = np.ascontiguousarray(padded.astype(np.float32) / 255.0)[None, ...]

        outputs = self._run_session("palm", blob)
        if len(outputs) < 2:
            raise AiError(f"Unexpected Palm Detection output count: {len(outputs)}")

        preds = outputs[0][0]
        logits = outputs[1][0, :, 0]
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -60.0, 60.0)))

        scale = float(max(w, h))
        pad_px = np.array([left / ratio, top / ratio], dtype=np.float64)

        cxy = preds[:, 0:2].astype(np.float64) / float(_PALM_INPUT_SIZE) + self._anchors
        wh = preds[:, 2:4].astype(np.float64) / float(_PALM_INPUT_SIZE)
        xy1 = (cxy - 0.5 * wh) * scale - pad_px
        xy2 = (cxy + 0.5 * wh) * scale - pad_px
        boxes = np.concatenate([xy1, xy2], axis=1)

        keep = _nms_xyxy(
            boxes,
            scores,
            score_threshold=self._palm_score_threshold,
            iou_threshold=self._palm_nms_threshold,
        )
        if not keep:
            return []

        results: list[tuple[np.ndarray, np.ndarray, float]] = []
        for idx in keep[: self._max_hands * 2]:
            palm_kp = (
                preds[idx, 4:18].reshape(7, 2).astype(np.float64) / float(_PALM_INPUT_SIZE)
                + self._anchors[idx]
            ) * scale - pad_px
            results.append((boxes[idx], palm_kp, float(scores[idx])))
        return results

    @staticmethod
    def _upright_angle_deg(p_wrist: np.ndarray, p_mid: np.ndarray) -> float:
        radians = math.pi * 0.5 - math.atan2(
            -(float(p_mid[1]) - float(p_wrist[1])),
            float(p_mid[0]) - float(p_wrist[0]),
        )
        radians = radians - 2.0 * math.pi * math.floor((radians + math.pi) / (2.0 * math.pi))
        return float(math.degrees(radians))

    def _roi_affine_from_palm(
        self,
        palm_box_xyxy: np.ndarray,
        palm_kp_7x2: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        cv2 = _import_cv2()
        angle_deg = self._upright_angle_deg(palm_kp_7x2[0], palm_kp_7x2[2])
        pcenter = np.array(
            [
                0.5 * (float(palm_box_xyxy[0]) + float(palm_box_xyxy[2])),
                0.5 * (float(palm_box_xyxy[1]) + float(palm_box_xyxy[3])),
            ],
            dtype=np.float64,
        )
        rmat = cv2.getRotationMatrix2D((float(pcenter[0]), float(pcenter[1])), angle_deg, 1.0)
        rot_kp = (rmat @ np.hstack([palm_kp_7x2, np.ones((7, 1), dtype=np.float64)]).T).T
        r_min = rot_kp.min(axis=0)
        r_max = rot_kp.max(axis=0)
        r_wh = np.maximum(8.0, r_max - r_min)
        r_center = 0.5 * (r_min + r_max) + np.array([0.0, -0.4], dtype=np.float64) * r_wh
        side = float(max(16.0, np.max(r_wh * 3.0)))

        orig_center = cv2.invertAffineTransform(rmat) @ np.array(
            [float(r_center[0]), float(r_center[1]), 1.0],
            dtype=np.float64,
        )
        scale = float(_HANDPOSE_INPUT_SIZE) / side
        mat = cv2.getRotationMatrix2D(
            (float(orig_center[0]), float(orig_center[1])),
            angle_deg,
            scale,
        )
        half = _HANDPOSE_INPUT_SIZE * 0.5
        mat[0, 2] += half - float(orig_center[0])
        mat[1, 2] += half - float(orig_center[1])
        return mat, scale

    def _roi_affine_from_landmarks(self, landmarks_21x2: np.ndarray) -> tuple[np.ndarray, float]:
        cv2 = _import_cv2()
        lm = np.asarray(landmarks_21x2, dtype=np.float64)[:, :2]
        angle_deg = self._upright_angle_deg(lm[0], lm[9])
        pcenter = lm.mean(axis=0)
        rmat = cv2.getRotationMatrix2D((float(pcenter[0]), float(pcenter[1])), angle_deg, 1.0)
        rot_lm = (rmat @ np.hstack([lm, np.ones((21, 1), dtype=np.float64)]).T).T
        r_min = rot_lm.min(axis=0)
        r_max = rot_lm.max(axis=0)
        r_wh = np.maximum(12.0, r_max - r_min)
        r_center = 0.5 * (r_min + r_max) + np.array([0.0, -0.1], dtype=np.float64) * r_wh
        side = float(max(24.0, np.max(r_wh * 1.65)))

        orig_center = cv2.invertAffineTransform(rmat) @ np.array(
            [float(r_center[0]), float(r_center[1]), 1.0],
            dtype=np.float64,
        )
        scale = float(_HANDPOSE_INPUT_SIZE) / side
        mat = cv2.getRotationMatrix2D(
            (float(orig_center[0]), float(orig_center[1])),
            angle_deg,
            scale,
        )
        half = _HANDPOSE_INPUT_SIZE * 0.5
        mat[0, 2] += half - float(orig_center[0])
        mat[1, 2] += half - float(orig_center[1])
        return mat, scale

    def _infer_handpose_from_affine(
        self,
        frame_rgb: np.ndarray,
        mat: np.ndarray,
        scale: float,
    ) -> HandDetection | None:
        cv2 = _import_cv2()
        h, w = frame_rgb.shape[:2]
        flags = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        crop = cv2.warpAffine(
            frame_rgb,
            mat,
            (_HANDPOSE_INPUT_SIZE, _HANDPOSE_INPUT_SIZE),
            flags=flags,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        blob = np.ascontiguousarray(crop.astype(np.float32) / 255.0)[None, ...]
        outputs = self._run_session("handpose", blob)
        if len(outputs) < 3:
            raise AiError(f"Unexpected Hand Landmark output count: {len(outputs)}")

        lm_raw = outputs[0]
        conf_raw = outputs[1]
        hand_raw = outputs[2]

        conf = float(np.asarray(conf_raw).reshape(-1)[0])
        if conf < self._hand_conf_threshold:
            return None

        hand_prob = float(np.asarray(hand_raw).reshape(-1)[0])
        handedness = "right" if hand_prob >= 0.5 else "left"

        lm3 = np.asarray(lm_raw, dtype=np.float64).reshape(21, 3)
        mat_inv = cv2.invertAffineTransform(mat)
        pts_frame = (mat_inv @ np.hstack([lm3[:, :2], np.ones((21, 1), dtype=np.float64)]).T).T
        lm_21 = np.ascontiguousarray(pts_frame, dtype=np.float32)

        x1 = float(np.clip(lm_21[:, 0].min(), 0.0, float(w)))
        y1 = float(np.clip(lm_21[:, 1].min(), 0.0, float(h)))
        x2 = float(np.clip(lm_21[:, 0].max(), 0.0, float(w)))
        y2 = float(np.clip(lm_21[:, 1].max(), 0.0, float(h)))
        return HandDetection(
            landmarks_21=lm_21,
            handedness=handedness,
            score=conf,
            bbox=(x1, y1, x2, y2),
        )

    @staticmethod
    def _dedup_detections(
        detections: Sequence[HandDetection],
        *,
        iou_threshold: float = 0.45,
    ) -> list[HandDetection]:
        ordered = sorted(detections, key=lambda d: d.score, reverse=True)
        kept: list[HandDetection] = []
        for det in ordered:
            if any(_box_iou_xyxy(det.bbox, k.bbox) > iou_threshold for k in kept):
                continue
            kept.append(det)
        return kept

    def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
        """Detect up to max_hands 21-keypoint hands on an upright RGB uint8 frame."""
        if frame_rgb.ndim != 3 or frame_rgb.shape[2] < 3:
            raise ValueError(f"Expected HxWx3 RGB frame, got shape {frame_rgb.shape}")
        if frame_rgb.shape[0] <= 0 or frame_rgb.shape[1] <= 0:
            return []

        rgb = np.ascontiguousarray(frame_rgb[..., :3], dtype=np.uint8)
        self._ensure_sessions()

        candidates: list[HandDetection] = []
        if self._prev_detections:
            for prev in self._prev_detections:
                mat, scale = self._roi_affine_from_landmarks(prev.landmarks_21)
                det = self._infer_handpose_from_affine(rgb, mat, scale)
                if det is not None:
                    candidates.append(det)
            candidates = self._dedup_detections(candidates)

        need_palm = (
            not candidates
            or len(candidates) < len(self._prev_detections)
            or self._redetect_interval <= 1
            or (self._frame_count % self._redetect_interval == 0)
        )
        if need_palm:
            palms = self._detect_palms(rgb)
            for pbox, pkp, _pscore in palms:
                pbox_tuple = (float(pbox[0]), float(pbox[1]), float(pbox[2]), float(pbox[3]))
                if any(_box_iou_xyxy(pbox_tuple, c.bbox) >= 0.35 for c in candidates):
                    continue
                mat, scale = self._roi_affine_from_palm(pbox, pkp)
                det = self._infer_handpose_from_affine(rgb, mat, scale)
                if det is not None:
                    candidates.append(det)
            candidates = self._dedup_detections(candidates)

        final_dets = candidates[: self._max_hands]
        self._prev_detections = list(final_dets)
        self._frame_count += 1
        return final_dets


def _draw_tapered_capsule(
    cv2_mod: Any,
    canvas: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    r0: float,
    r1: float,
) -> None:
    """Draw a smooth tapered capsule connecting p0 (radius r0) to p1 (radius r1)."""
    rad0 = max(1, int(round(r0)))
    rad1 = max(1, int(round(r1)))
    c0 = (int(round(float(p0[0]))), int(round(float(p0[1]))))
    c1 = (int(round(float(p1[0]))), int(round(float(p1[1]))))
    cv2_mod.circle(canvas, c0, rad0, 255, -1, cv2_mod.LINE_AA)
    cv2_mod.circle(canvas, c1, rad1, 255, -1, cv2_mod.LINE_AA)

    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    if length <= 1e-3:
        return
    perp = np.array([-vec[1] / length, vec[0] / length], dtype=np.float32)
    quad = np.array(
        [
            p0 + perp * float(r0),
            p1 + perp * float(r1),
            p1 - perp * float(r1),
            p0 - perp * float(r0),
        ],
        dtype=np.float32,
    )
    cv2_mod.fillConvexPoly(canvas, np.rint(quad).astype(np.int32), 255, cv2_mod.LINE_AA)


def rasterize_hand_mask(
    frame_rgb: np.ndarray,
    detections: Sequence[HandDetection],
    *,
    refine_with_skin_tone: bool = True,
) -> np.ndarray:
    """Rasterize anatomical palm + tapered finger capsules with optional palm color affinity."""
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB frame, got shape {frame_rgb.shape}")
    h, w = frame_rgb.shape[:2]
    if h <= 0 or w <= 0 or not detections:
        return np.zeros((max(0, h), max(0, w)), dtype=np.uint8)

    cv2 = _import_cv2()
    out_mask = np.zeros((h, w), dtype=np.uint8)

    for det in detections:
        lm = np.asarray(det.landmarks_21, dtype=np.float32)[:, :2]
        palm_scale = max(8.0, float(np.linalg.norm(lm[9] - lm[0])))
        pad = int(math.ceil(palm_scale * 0.45)) + 6

        x0 = max(0, int(math.floor(float(lm[:, 0].min()))) - pad)
        y0 = max(0, int(math.floor(float(lm[:, 1].min()))) - pad)
        x1 = min(w, int(math.ceil(float(lm[:, 0].max()))) + pad)
        y1 = min(h, int(math.ceil(float(lm[:, 1].max()))) + pad)
        if x1 <= x0 or y1 <= y0:
            continue

        cw = x1 - x0
        ch = y1 - y0
        loc = lm - np.array([float(x0), float(y0)], dtype=np.float32)

        geom = np.zeros((ch, cw), dtype=np.uint8)
        core = np.zeros((ch, cw), dtype=np.uint8)
        palm_sample = np.zeros((ch, cw), dtype=np.uint8)

        palm_poly = loc[[0, 1, 2, 5, 9, 13, 17]]
        palm_center = palm_poly.mean(axis=0)
        cv2.fillConvexPoly(geom, np.rint(palm_poly).astype(np.int32), 255, cv2.LINE_AA)

        inner_palm_poly = palm_center[None, :] + (palm_poly - palm_center[None, :]) * 0.72
        cv2.fillConvexPoly(core, np.rint(inner_palm_poly).astype(np.int32), 255, cv2.LINE_AA)

        sample_poly = palm_center[None, :] + (loc[[0, 1, 5, 9, 13, 17]] - palm_center[None, :]) * 0.65
        cv2.fillConvexPoly(palm_sample, np.rint(sample_poly).astype(np.int32), 255, cv2.LINE_AA)

        wrist_heel = 0.5 * (loc[0] + loc[9])
        cv2.circle(
            geom,
            (int(round(float(wrist_heel[0]))), int(round(float(wrist_heel[1])))),
            max(2, int(round(0.26 * palm_scale))),
            255,
            -1,
            cv2.LINE_AA,
        )
        for k_idx in (0, 1, 2, 5, 9, 13, 17):
            cv2.circle(
                geom,
                (int(round(float(loc[k_idx, 0]))), int(round(float(loc[k_idx, 1])))),
                max(1, int(round(0.145 * palm_scale))),
                255,
                -1,
                cv2.LINE_AA,
            )

        for chain in _FINGER_CHAINS:
            for i0, i1, r0_f, r1_f in chain:
                r0 = r0_f * palm_scale
                r1 = r1_f * palm_scale
                _draw_tapered_capsule(cv2, geom, loc[i0], loc[i1], r0, r1)
                _draw_tapered_capsule(cv2, core, loc[i0], loc[i1], 0.50 * r0, 0.50 * r1)
            # Extend slightly past distal landmark to cover rounded fingertip pad.
            tip_prev, tip_idx, _rf0, rf1 = chain[-1]
            tip_ext = loc[tip_idx] + 0.12 * (loc[tip_idx] - loc[tip_prev])
            tip_r = rf1 * palm_scale * 0.92
            _draw_tapered_capsule(cv2, geom, loc[tip_idx], tip_ext, tip_r, tip_r * 0.85)
            _draw_tapered_capsule(cv2, core, loc[tip_idx], tip_ext, 0.50 * tip_r, 0.42 * tip_r)

        alpha = geom.astype(np.float32) / 255.0

        if refine_with_skin_tone:
            crop_rgb = np.ascontiguousarray(frame_rgb[y0:y1, x0:x1, :3], dtype=np.uint8)
            ycrcb = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
            sample_mask = palm_sample > 127
            if int(sample_mask.sum()) < 8:
                sample_mask = core > 127
            if int(sample_mask.sum()) >= 8:
                samples = ycrcb[sample_mask]
                med = np.median(samples, axis=0)
                mad = np.median(np.abs(samples - med[None, :]), axis=0)
                sig_y = max(32.0, 3.0 * 1.4826 * float(mad[0]))
                sig_cr = max(12.0, 2.5 * 1.4826 * float(mad[1]))
                sig_cb = max(12.0, 2.5 * 1.4826 * float(mad[2]))
                dist = np.sqrt(
                    ((ycrcb[..., 1] - float(med[1])) / sig_cr) ** 2
                    + ((ycrcb[..., 2] - float(med[2])) / sig_cb) ** 2
                    + 0.15 * ((ycrcb[..., 0] - float(med[0])) / sig_y) ** 2
                )
                affinity = np.clip(1.35 - 0.45 * dist, 0.0, 1.0)
                core_f = core.astype(np.float32) / 255.0
                eff_weight = np.maximum(0.85 * core_f, affinity)
                alpha = alpha * eff_weight

        sigma = min(3.5, max(0.85, 0.03 * palm_scale))
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=sigma, sigmaY=sigma)
        hand_u8 = np.rint(np.clip(alpha * 1.06, 0.0, 1.0) * 255.0).astype(np.uint8)
        out_mask[y0:y1, x0:x1] = np.maximum(out_mask[y0:y1, x0:x1], hand_u8)

    return out_mask
