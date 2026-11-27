"""Local Robust Video Matting (RVM) ONNX + DirectML matte generator and cache helpers."""

from __future__ import annotations

import functools
import hashlib
import struct
import threading
import time
import traceback
import zlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import av
import numpy as np

from layercut.ai.hand_detector import HandDetector, OnnxHandDetector, rasterize_hand_mask
from layercut.ai.model_manager import (
    AiError,
    AiRuntimeUnavailableError,
    MatteCancelledError,
    append_ai_cutout_log,
    resolve_rvm_model_path,
)
from layercut.core.media_probe import IMAGE_EXTENSIONS, MediaInfo, normalize_rotation_ccw
from layercut.core.models import CutoutMode
from layercut.paths import ai_masks_dir


def _import_ort() -> Any:
    """Lazy-import onnxruntime so core/render/UI stay decoupled when AI extras are absent."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise AiRuntimeUnavailableError(
            "AI Auto-Cutout requires onnxruntime-directml. Install with: uv sync --extra ai"
        ) from exc
    return ort


@functools.lru_cache(maxsize=1)
def probe_ai_provider_label() -> str:
    """Return a concise badge label describing available ONNX Runtime execution providers."""
    try:
        ort = _import_ort()
    except AiRuntimeUnavailableError:
        return "Unavailable"
    providers = ort.get_available_providers()
    if "DmlExecutionProvider" in providers:
        return "GPU (DirectML)"
    if "CPUExecutionProvider" in providers:
        return "CPU"
    return "Unavailable"


def select_downsample_ratio(width: int, height: int) -> float:
    """Select RVM downsample_ratio tuned for 1080p (0.25), 720p (0.375), and <=540p (0.5)."""
    w = max(1, int(width))
    h = max(1, int(height))
    short_edge = min(w, h)
    long_edge = max(w, h)
    if short_edge >= 900 or long_edge > 1440:
        return 0.25
    if short_edge > 540:
        return 0.375
    return 0.5


def matte_cache_path(
    source_path: str | Path,
    *,
    rotation: int = 0,
    cutout_mode: CutoutMode | str = CutoutMode.BODY,
    is_image: bool | None = None,
    cache_root: Path | None = None,
) -> Path:
    """Return stat-keyed cache path (.png for images, .mp4 for videos) inside ai_masks_dir()."""
    p = Path(source_path).resolve()
    st = p.stat()
    rot = normalize_rotation_ccw(rotation)
    mode = CutoutMode(cutout_mode)
    img_flag = bool(is_image) if is_image is not None else (p.suffix.lower() in IMAGE_EXTENSIONS)
    kind_tag = "img" if img_flag else "vid"
    ext = ".png" if img_flag else ".mp4"
    mode_tag = "rvm_v1" if mode is CutoutMode.BODY else f"rvm_v1|{mode.value}"
    digest = hashlib.sha256(
        f"{p}|{st.st_size}|{st.st_mtime_ns}|{rot}|{kind_tag}|{mode_tag}".encode("utf-8")
    ).hexdigest()[:24]
    root = cache_root if cache_root is not None else ai_masks_dir(ensure_exists=True)
    root.mkdir(parents=True, exist_ok=True)
    return root / f"matte_{digest}{ext}"


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def write_grayscale_png(output_path: str | Path, gray: np.ndarray) -> Path:
    """Write an HxW uint8 grayscale array atomically as a lossless 8-bit PNG."""
    arr = np.ascontiguousarray(gray, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale array, got shape {arr.shape}")
    h, w = arr.shape
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_name(target.name + ".part")
    part_path.unlink(missing_ok=True)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))
    idat = zlib.compress(raw_rows, level=6)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
    try:
        part_path.write_bytes(png_bytes)
        part_path.replace(target)
        return target
    except Exception:
        part_path.unlink(missing_ok=True)
        raise


def _even_pad_gray(gray: np.ndarray) -> np.ndarray:
    """Ensure even (H, W) for yuvj420p H.264 matte encoding by clamping border rows/cols."""
    h, w = gray.shape[:2]
    pad_h = h % 2
    pad_w = w % 2
    if pad_h == 0 and pad_w == 0:
        return np.ascontiguousarray(gray, dtype=np.uint8)
    return np.ascontiguousarray(
        np.pad(gray, ((0, pad_h), (0, pad_w)), mode="edge"),
        dtype=np.uint8,
    )


def _resolve_frame_rotation_ccw(
    frame: Any,
    stream: Any,
    rotation_override: int | None = None,
) -> int:
    """Resolve counter-clockwise frame rotation in {0, 90, 180, 270} matching ProxyDecoder."""
    if rotation_override is not None:
        return normalize_rotation_ccw(rotation_override)

    raw_rot = getattr(frame, "rotation", None)
    if raw_rot:
        try:
            return normalize_rotation_ccw(float(raw_rot))
        except (TypeError, ValueError):
            pass

    metadata = getattr(stream, "metadata", None) if stream is not None else None
    if isinstance(metadata, Mapping):
        for key, value in metadata.items():
            if str(key).lower() == "rotate":
                try:
                    return normalize_rotation_ccw(-float(value))
                except (TypeError, ValueError):
                    pass

    return 0


def _apply_rotation_ccw(arr: np.ndarray, rot_ccw: int) -> np.ndarray:
    """Rotate an HxWxC array counter-clockwise by rot_ccw degrees, returning contiguous uint8."""
    k = (normalize_rotation_ccw(rot_ccw) // 90) % 4
    if k != 0:
        arr = np.rot90(arr, k=k)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def write_grayscale_mp4(
    output_path: str | Path,
    frames: list[np.ndarray] | tuple[np.ndarray, ...],
    *,
    fps: float = 30.0,
) -> Path:
    """Encode HxW uint8 grayscale frames into a full-range yuvj420p H.264 MP4 atomically."""
    if not frames:
        raise ValueError("Cannot write grayscale MP4 from empty frame sequence")
    first = _even_pad_gray(frames[0])
    out_h, out_w = first.shape[:2]
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_name(f"{target.stem}.part{target.suffix}")
    part_path.unlink(missing_ok=True)

    rate_frac = Fraction(max(1.0, float(fps))).limit_denominator(1001)
    container = None
    try:
        container = av.open(str(part_path), mode="w")
        stream = container.add_stream("libx264", rate=rate_frac)
        stream.width = out_w
        stream.height = out_h
        stream.pix_fmt = "yuvj420p"
        stream.options = {
            "preset": "veryfast",
            "crf": "10",
            "x264-params": "range=pc:colorprim=bt709:transfer=bt709:colormatrix=bt709",
        }
        for idx, frame_gray in enumerate(frames):
            even_gray = _even_pad_gray(frame_gray)
            vf = av.VideoFrame.from_ndarray(even_gray, format="gray").reformat(
                format="yuvj420p"
            )
            vf.pts = idx
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)
        container.close()
        container = None
        part_path.replace(target)
        return target
    except Exception:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass
        part_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class MatteProgress:
    """Progress snapshot emitted while downloading or inferring an AI matte."""

    stage: str
    frame_index: int
    total_frames: int
    fraction: float
    fps: float
    eta_seconds: float | None
    provider_label: str


@runtime_checkable
class MatteEngine(Protocol):
    """Protocol for local or test-mocked video/image matte engines."""

    @property
    def active_provider_label(self) -> str: ...

    def generate_matte(
        self,
        source_path: str | Path,
        output_matte_path: str | Path,
        *,
        media_info: MediaInfo | None = None,
        on_progress: Callable[[MatteProgress], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path: ...


class RvmOnnxMatteEngine:
    """Robust Video Matting (MobileNetV3 ONNX) + optional Hand Recognition matte engine."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        prefer_directml: bool = True,
        hand_detector: HandDetector | None = None,
    ) -> None:
        self._model_path = Path(model_path) if model_path is not None else None
        self._prefer_directml = bool(prefer_directml)
        self._hand_detector = hand_detector
        self._session: Any = None
        self._provider_label: str = probe_ai_provider_label() if prefer_directml else "CPU"
        self._lock = threading.Lock()

    @property
    def active_provider_label(self) -> str:
        return self._provider_label

    def _create_session(self, *, force_cpu: bool = False) -> Any:
        ort = _import_ort()
        model_file = (
            self._model_path
            if self._model_path is not None
            else resolve_rvm_model_path(ensure_dir=False)
        )
        if not model_file.is_file():
            raise FileNotFoundError(f"RVM ONNX model not found: {model_file}")

        sess_opts = ort.SessionOptions()
        # Safeguard: RVM recurrent states r1i..r4i change shape after frame 0;
        # DirectML requires mem_pattern disabled and sequential execution.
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
                f"DmlExecutionProvider InferenceSession failed; falling back to CPU:\n"
                f"{traceback.format_exc()}"
            )
            sess = ort.InferenceSession(
                str(model_file),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )

        active = sess.get_providers()
        self._provider_label = (
            "GPU (DirectML)" if "DmlExecutionProvider" in active else "CPU"
        )
        return sess

    def _ensure_session(self) -> Any:
        with self._lock:
            if self._session is None:
                self._session = self._create_session(force_cpu=False)
            return self._session

    @staticmethod
    def _initial_recurrent_states() -> list[np.ndarray]:
        return [np.zeros((1, 1, 1, 1), dtype=np.float32) for _ in range(4)]

    @staticmethod
    def _rgb_to_rvm_tensor(rgb: np.ndarray) -> np.ndarray:
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        return np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)

    @staticmethod
    def _pha_to_uint8(pha: np.ndarray) -> np.ndarray:
        arr = np.asarray(pha, dtype=np.float32)
        while arr.ndim > 2:
            arr = arr[0]
        return np.ascontiguousarray(
            np.rint(np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        )

    def _run_step(
        self,
        src_tensor: np.ndarray,
        states: list[np.ndarray],
        downsample_arr: np.ndarray,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        sess = self._ensure_session()
        inputs = {
            "src": src_tensor,
            "r1i": states[0],
            "r2i": states[1],
            "r3i": states[2],
            "r4i": states[3],
            "downsample_ratio": downsample_arr,
        }
        try:
            outputs = sess.run(None, inputs)
        except Exception:
            if self._provider_label == "CPU":
                raise
            append_ai_cutout_log(
                f"DmlExecutionProvider sess.run() failed; falling back to CPU:\n"
                f"{traceback.format_exc()}"
            )
            with self._lock:
                self._session = self._create_session(force_cpu=True)
                sess = self._session
            outputs = sess.run(None, inputs)

        # RVM ONNX exports [fgr, pha, r1o, r2o, r3o, r4o]
        if len(outputs) >= 6:
            pha = outputs[1]
            next_states = [np.ascontiguousarray(outputs[i], dtype=np.float32) for i in range(2, 6)]
        elif len(outputs) == 5:
            pha = outputs[0]
            next_states = [np.ascontiguousarray(outputs[i], dtype=np.float32) for i in range(1, 5)]
        else:
            raise AiError(f"Unexpected RVM ONNX output count: {len(outputs)}")
        return self._pha_to_uint8(pha), next_states

    def generate_matte(
        self,
        source_path: str | Path,
        output_matte_path: str | Path,
        *,
        media_info: MediaInfo | None = None,
        cutout_mode: CutoutMode | str = CutoutMode.BODY,
        hand_detector: HandDetector | None = None,
        on_progress: Callable[[MatteProgress], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        """Run sequential RVM and/or 21-keypoint hand matte inference over source_path."""
        if cancel_event is not None and cancel_event.is_set():
            raise MatteCancelledError("AI matte generation cancelled")

        mode = CutoutMode(cutout_mode)
        src_file = Path(source_path)
        if not src_file.is_file():
            raise FileNotFoundError(f"Source media does not exist: {src_file}")

        out_file = Path(output_matte_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        is_image = (
            bool(media_info.is_image)
            if media_info is not None
            else (src_file.suffix.lower() in IMAGE_EXTENSIONS)
        )
        rot_override = media_info.rotation if media_info is not None else None

        active_detector: HandDetector | None = None
        if mode in (CutoutMode.BODY_PLUS_HANDS, CutoutMode.HANDS_ONLY):
            active_detector = (
                hand_detector
                if hand_detector is not None
                else (
                    self._hand_detector
                    if self._hand_detector is not None
                    else OnnxHandDetector(prefer_directml=self._prefer_directml)
                )
            )
            active_detector.reset()

        # Warm session early so provider badge is known before frame 0 progress.
        if mode in (CutoutMode.BODY, CutoutMode.BODY_PLUS_HANDS):
            self._ensure_session()
        elif active_detector is not None:
            self._provider_label = active_detector.active_provider_label

        if is_image:
            with av.open(str(src_file)) as in_container:
                if not in_container.streams.video:
                    raise AiError(f"No video stream in image: {src_file}")
                stream = in_container.streams.video[0]
                frame = next(in_container.decode(stream), None)
                if frame is None:
                    raise AiError(f"Could not decode image frame from {src_file}")
                rot_ccw = _resolve_frame_rotation_ccw(frame, stream, rot_override)
                rgb = _apply_rotation_ccw(frame.to_ndarray(format="rgb24"), rot_ccw)

            if cancel_event is not None and cancel_event.is_set():
                raise MatteCancelledError("AI matte generation cancelled")

            h, w = rgb.shape[:2]
            t0 = time.monotonic()
            if mode is CutoutMode.HANDS_ONLY:
                assert active_detector is not None
                dets = active_detector.detect(rgb)
                gray = rasterize_hand_mask(rgb, dets, refine_with_skin_tone=True)
                self._provider_label = active_detector.active_provider_label
            else:
                ratio = select_downsample_ratio(w, h)
                ds_arr = np.array([ratio], dtype=np.float32)
                gray, _ = self._run_step(
                    self._rgb_to_rvm_tensor(rgb),
                    self._initial_recurrent_states(),
                    ds_arr,
                )
                if mode is CutoutMode.BODY_PLUS_HANDS and active_detector is not None:
                    dets = active_detector.detect(rgb)
                    hand_gray = rasterize_hand_mask(rgb, dets, refine_with_skin_tone=True)
                    gray = np.maximum(gray, hand_gray)

            elapsed = max(1e-4, time.monotonic() - t0)
            if out_file.suffix.lower() == ".mp4":
                write_grayscale_mp4(out_file, [gray], fps=30.0)
            else:
                write_grayscale_png(out_file, gray)

            if on_progress is not None:
                on_progress(
                    MatteProgress(
                        stage="inferring",
                        frame_index=1,
                        total_frames=1,
                        fraction=1.0,
                        fps=1.0 / elapsed,
                        eta_seconds=0.0,
                        provider_label=self._provider_label,
                    )
                )
            return out_file

        part_path = out_file.with_name(f"{out_file.stem}.part{out_file.suffix}")
        part_path.unlink(missing_ok=True)
        out_container = None
        in_container = None

        def _close_containers() -> None:
            nonlocal out_container, in_container
            if out_container is not None:
                try:
                    out_container.close()
                except Exception:
                    pass
                out_container = None
            if in_container is not None:
                try:
                    in_container.close()
                except Exception:
                    pass
                in_container = None

        try:
            in_container = av.open(str(src_file))
            if not in_container.streams.video:
                raise AiError(f"No video stream in media: {src_file}")
            in_stream = in_container.streams.video[0]
            in_stream.thread_type = "AUTO"

            avg_rate = in_stream.average_rate or Fraction(30, 1)
            fps_float = float(avg_rate) if float(avg_rate) > 0.0 else 30.0
            total_frames = int(in_stream.frames or 0)
            if total_frames <= 0:
                if media_info is not None and media_info.duration > 0.0:
                    total_frames = max(1, int(round(media_info.duration * fps_float)))
                elif in_stream.duration and in_stream.time_base:
                    dur_sec = float(in_stream.duration * in_stream.time_base)
                    total_frames = max(1, int(round(dur_sec * fps_float)))

            states = self._initial_recurrent_states()
            ds_arr: np.ndarray | None = None
            out_stream: Any = None
            # Standard MP4 90kHz timebase applied to both stream and codec_context prevents
            # codec_context.time_base = 1/rate rounding VFR burst frames to duplicate PTS.
            out_time_base = Fraction(1, 90000)
            last_pts = -1
            start_pts = int(in_stream.start_time) if in_stream.start_time is not None else 0
            in_tb = in_stream.time_base or Fraction(1, 30)

            t_start = time.monotonic()
            frame_idx = 0

            for frame in in_container.decode(in_stream):
                if cancel_event is not None and cancel_event.is_set():
                    raise MatteCancelledError("AI matte generation cancelled")

                rot_ccw = _resolve_frame_rotation_ccw(frame, in_stream, rot_override)
                rgb = _apply_rotation_ccw(frame.to_ndarray(format="rgb24"), rot_ccw)
                h, w = rgb.shape[:2]

                if mode is CutoutMode.HANDS_ONLY:
                    assert active_detector is not None
                    dets = active_detector.detect(rgb)
                    gray = rasterize_hand_mask(rgb, dets, refine_with_skin_tone=True)
                    self._provider_label = active_detector.active_provider_label
                else:
                    if ds_arr is None:
                        ds_arr = np.array([select_downsample_ratio(w, h)], dtype=np.float32)
                    gray, states = self._run_step(self._rgb_to_rvm_tensor(rgb), states, ds_arr)
                    if mode is CutoutMode.BODY_PLUS_HANDS and active_detector is not None:
                        dets = active_detector.detect(rgb)
                        hand_gray = rasterize_hand_mask(rgb, dets, refine_with_skin_tone=True)
                        gray = np.maximum(gray, hand_gray)

                even_gray = _even_pad_gray(gray)
                eh, ew = even_gray.shape[:2]

                if out_container is None:
                    out_container = av.open(str(part_path), mode="w")
                    rate_frac = Fraction(fps_float).limit_denominator(1001)
                    out_stream = out_container.add_stream("libx264", rate=rate_frac)
                    out_stream.width = ew
                    out_stream.height = eh
                    out_stream.pix_fmt = "yuvj420p"
                    out_stream.time_base = out_time_base
                    out_stream.codec_context.time_base = out_time_base
                    out_stream.options = {
                        "preset": "veryfast",
                        "crf": "10",
                        "x264-params": "range=pc:colorprim=bt709:transfer=bt709:colormatrix=bt709",
                    }

                vf = av.VideoFrame.from_ndarray(even_gray, format="gray").reformat(
                    format="yuvj420p"
                )
                if frame.pts is not None:
                    pts_sec = max(0.0, float((frame.pts - start_pts) * in_tb))
                else:
                    pts_sec = frame_idx / fps_float
                pts_ticks = int(round(pts_sec * 90000.0))
                if pts_ticks <= last_pts:
                    pts_ticks = last_pts + 1
                last_pts = pts_ticks
                vf.pts = pts_ticks
                vf.time_base = out_time_base

                for pkt in out_stream.encode(vf):
                    out_container.mux(pkt)

                frame_idx += 1
                elapsed = max(1e-4, time.monotonic() - t_start)
                cur_fps = frame_idx / elapsed
                if total_frames > 0:
                    denom = max(total_frames, frame_idx)
                    frac = min(0.99, frame_idx / float(denom))
                    rem = max(0, denom - frame_idx)
                    eta = rem / cur_fps if cur_fps > 0.0 else None
                else:
                    frac = 0.0
                    eta = None
                if on_progress is not None:
                    on_progress(
                        MatteProgress(
                            stage="inferring",
                            frame_index=frame_idx,
                            total_frames=max(total_frames, frame_idx),
                            fraction=frac,
                            fps=cur_fps,
                            eta_seconds=eta,
                            provider_label=self._provider_label,
                        )
                    )

            if frame_idx == 0 or out_container is None or out_stream is None:
                raise AiError(f"Decoded 0 video frames from {src_file}")

            if cancel_event is not None and cancel_event.is_set():
                raise MatteCancelledError("AI matte generation cancelled")

            for pkt in out_stream.encode(None):
                out_container.mux(pkt)
            _close_containers()

            part_path.replace(out_file)
            elapsed_total = max(1e-4, time.monotonic() - t_start)
            if on_progress is not None:
                on_progress(
                    MatteProgress(
                        stage="inferring",
                        frame_index=frame_idx,
                        total_frames=frame_idx,
                        fraction=1.0,
                        fps=frame_idx / elapsed_total,
                        eta_seconds=0.0,
                        provider_label=self._provider_label,
                    )
                )
            return out_file
        except MatteCancelledError:
            _close_containers()
            part_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            _close_containers()
            part_path.unlink(missing_ok=True)
            if isinstance(exc, AiError):
                raise
            raise AiError(f"AI matte generation failed: {exc}") from exc
        finally:
            _close_containers()
