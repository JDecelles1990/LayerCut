"""Unit tests for local AI RVM ONNX DirectML engine, caching, downloader, and matte parity."""

from __future__ import annotations

import io
import os
import struct
import subprocess
import threading
import time
from pathlib import Path

import av
import numpy as np
import pytest

from layercut.ai import (
    AiError,
    MatteCancelledError,
    MatteEngine,
    MatteProgress,
    RvmOnnxMatteEngine,
    ensure_hand_models,
    ensure_rvm_model,
    matte_cache_path,
    probe_ai_provider_label,
    select_downsample_ratio,
    write_grayscale_mp4,
    write_grayscale_png,
)
from layercut.core.media_probe import probe_media
from layercut.core.models import Clip, CutoutEffect, CutoutMode, Project, ResolutionPreset, Track, TrackKind
from layercut.paths import find_ffmpeg, subprocess_creationflags
from layercut.preview.proxy_decoder import ProxyDecoder


class _FakeChunkedResponse:
    def __init__(self, payload: bytes, chunk_limit: int = 4096) -> None:
        self._buf = io.BytesIO(payload)
        self._limit = chunk_limit
        self.headers = {"Content-Length": str(len(payload))}
        self.closed = False

    def read(self, n: int = -1) -> bytes:
        size = self._limit if n < 0 else min(n, self._limit)
        return self._buf.read(size)

    def close(self) -> None:
        self.closed = True


def _pb_varint(n: int) -> bytes:
    out = bytearray()
    val = int(n)
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_len(field_num: int, data: bytes) -> bytes:
    return _pb_varint((field_num << 3) | 2) + _pb_varint(len(data)) + data


def _pb_varint_field(field_num: int, val: int) -> bytes:
    return _pb_varint((field_num << 3) | 0) + _pb_varint(val)


def _pb_str(field_num: int, text: str) -> bytes:
    return _pb_len(field_num, text.encode("utf-8"))


def _make_value_info(name: str, elem_type: int, dims: list[int | str]) -> bytes:
    dim_msgs = b""
    for d in dims:
        if isinstance(d, int):
            dim_msgs += _pb_len(1, _pb_varint_field(1, d))
        else:
            dim_msgs += _pb_len(1, _pb_str(2, d))
    tensor_type = _pb_varint_field(1, elem_type) + _pb_len(2, dim_msgs)
    type_proto = _pb_len(1, tensor_type)
    return _pb_str(1, name) + _pb_len(2, type_proto)


def _make_node(op_type: str, inputs: list[str], outputs: list[str], attrs: list[bytes] = ()) -> bytes:
    msg = b"".join(_pb_str(1, inp) for inp in inputs)
    msg += b"".join(_pb_str(2, out) for out in outputs)
    msg += _pb_str(4, op_type)
    for a in attrs:
        msg += _pb_len(5, a)
    return msg


def _make_float_tensor(name: str, dims: list[int], values: list[float]) -> bytes:
    # TensorProto: dims=1, data_type=2 (FLOAT=1), name=8, raw_data=9
    raw = struct.pack(f"<{len(values)}f", *values)
    return (
        b"".join(_pb_varint_field(1, d) for d in dims)
        + _pb_varint_field(2, 1)
        + _pb_str(8, name)
        + _pb_len(9, raw)
    )


def _build_minimal_rvm_signature_onnx() -> bytes:
    """Build a valid tiny ONNX graph matching RVM's 6-input/6-output signature via raw protobuf."""
    # Inputs: src [1,3,H,W], r1i..r4i [1,1,HR,WR], downsample_ratio [1]
    # Outputs: fgr=Identity(src), pha=Conv_1x1(src, [1/3,1/3,1/3]), r1o..r4o=Identity(r1i..r4i)
    FLOAT = 1
    inputs = [
        _make_value_info("src", FLOAT, [1, 3, "H", "W"]),
        _make_value_info("r1i", FLOAT, [1, 1, "HR", "WR"]),
        _make_value_info("r2i", FLOAT, [1, 1, "HR", "WR"]),
        _make_value_info("r3i", FLOAT, [1, 1, "HR", "WR"]),
        _make_value_info("r4i", FLOAT, [1, 1, "HR", "WR"]),
        _make_value_info("downsample_ratio", FLOAT, [1]),
    ]
    outputs = [
        _make_value_info("fgr", FLOAT, [1, 3, "H", "W"]),
        _make_value_info("pha", FLOAT, [1, 1, "H", "W"]),
        _make_value_info("r1o", FLOAT, [1, 1, "HR", "WR"]),
        _make_value_info("r2o", FLOAT, [1, 1, "HR", "WR"]),
        _make_value_info("r3o", FLOAT, [1, 1, "HR", "WR"]),
        _make_value_info("r4o", FLOAT, [1, 1, "HR", "WR"]),
    ]
    weight_init = _make_float_tensor("w_mean", [1, 3, 1, 1], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    nodes = [
        _make_node("Identity", ["src"], ["fgr"]),
        _make_node("Conv", ["src", "w_mean"], ["pha"]),
        _make_node("Identity", ["r1i"], ["r1o"]),
        _make_node("Identity", ["r2i"], ["r2o"]),
        _make_node("Identity", ["r3i"], ["r3o"]),
        _make_node("Identity", ["r4i"], ["r4o"]),
    ]
    graph = (
        b"".join(_pb_len(1, n) for n in nodes)
        + _pb_str(2, "mini_rvm")
        + _pb_len(5, weight_init)
        + b"".join(_pb_len(11, inp) for inp in inputs)
        + b"".join(_pb_len(12, out) for out in outputs)
    )
    opset = _pb_varint_field(2, 13)
    return (
        _pb_varint_field(1, 8)  # ir_version = 8
        + _pb_len(8, opset)
        + _pb_len(7, graph)
    )


def test_select_downsample_ratio_and_cache_key_invalidation(
    tmp_path: Path,
    make_color_clip,
    make_png_image,
) -> None:
    assert select_downsample_ratio(1920, 1080) == 0.25
    assert select_downsample_ratio(1080, 1920) == 0.25
    assert select_downsample_ratio(1280, 720) == 0.375
    assert select_downsample_ratio(720, 1280) == 0.375
    assert select_downsample_ratio(960, 540) == 0.5
    assert select_downsample_ratio(640, 360) == 0.5

    vid = make_color_clip("src.mp4", "#336699", duration=0.5, width=320, height=180)
    png = make_png_image("still.png", "#22AA66", width=320, height=180)
    cache_root = tmp_path / "ai_masks"

    c_vid0 = matte_cache_path(vid, rotation=0, is_image=False, cache_root=cache_root)
    c_vid_body = matte_cache_path(
        vid, rotation=0, cutout_mode=CutoutMode.BODY, is_image=False, cache_root=cache_root
    )
    c_vid_bph = matte_cache_path(
        vid, rotation=0, cutout_mode=CutoutMode.BODY_PLUS_HANDS, is_image=False, cache_root=cache_root
    )
    c_vid_hands = matte_cache_path(
        vid, rotation=0, cutout_mode=CutoutMode.HANDS_ONLY, is_image=False, cache_root=cache_root
    )
    c_vid90 = matte_cache_path(vid, rotation=90, is_image=False, cache_root=cache_root)
    c_png = matte_cache_path(png, rotation=0, is_image=True, cache_root=cache_root)

    assert c_vid0.suffix == ".mp4"
    assert c_png.suffix == ".png"
    assert c_vid0 == c_vid_body
    assert len({c_vid0, c_vid_bph, c_vid_hands, c_vid90}) == 4

    # Changing mtime_ns invalidates cache key.
    st = vid.stat()
    os.utime(vid, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    c_vid_new_mtime = matte_cache_path(vid, rotation=0, is_image=False, cache_root=cache_root)
    assert c_vid_new_mtime != c_vid0


def test_ensure_rvm_model_atomic_download_and_cancel_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LAYERCUT_RVM_MODEL_PATH", raising=False)
    monkeypatch.setattr("layercut.ai.model_manager.models_dir", lambda ensure_exists=False: tmp_path / "models")
    monkeypatch.setattr("layercut.ai.model_manager.assets_dir", lambda: tmp_path / "no_assets")

    payload = b"ONNX" * 5000
    events: list[tuple[int, int]] = []
    cancel_ev = threading.Event()

    def _cancel_opener(_url: str) -> _FakeChunkedResponse:
        cancel_ev.set()
        return _FakeChunkedResponse(payload, chunk_limit=2048)

    with pytest.raises(MatteCancelledError):
        ensure_rvm_model(
            on_progress=lambda dl, tot: events.append((dl, tot)),
            cancel_event=cancel_ev,
            opener=_cancel_opener,
        )
    assert not (tmp_path / "models" / "rvm_mobilenetv3_fp32.onnx").exists()
    assert not (tmp_path / "models" / "rvm_mobilenetv3_fp32.onnx.part").exists()

    # Successful atomic download
    dl_path = ensure_rvm_model(
        on_progress=lambda dl, tot: events.append((dl, tot)),
        cancel_event=threading.Event(),
        opener=lambda _url: _FakeChunkedResponse(payload, chunk_limit=4096),
    )
    assert dl_path.is_file()
    assert dl_path.read_bytes() == payload
    assert not dl_path.with_suffix(".onnx.part").exists()
    assert events and events[-1][0] == len(payload)


def test_ensure_hand_models_atomic_download_sha256_verify_and_env_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LAYERCUT_PALM_MODEL_PATH", raising=False)
    monkeypatch.delenv("LAYERCUT_HANDPOSE_MODEL_PATH", raising=False)
    monkeypatch.setattr("layercut.ai.model_manager.models_dir", lambda ensure_exists=False: tmp_path / "models")
    monkeypatch.setattr("layercut.ai.model_manager.assets_dir", lambda: tmp_path / "no_assets")

    palm_bytes = b"PALM" * 4096
    hp_bytes = b"HANDPOSE" * 2048

    # Safeguard #3: Official SHA-256 verification rejects corrupted payload and cleans .part cleanly.
    with pytest.raises(AiError, match="SHA-256 mismatch"):
        ensure_hand_models(
            opener=lambda u: _FakeChunkedResponse(palm_bytes if "palm" in u else hp_bytes),
            verify_sha256=True,
        )
    assert not (tmp_path / "models" / "palm_detection_mediapipe_2023feb.onnx").exists()
    assert not (tmp_path / "models" / "palm_detection_mediapipe_2023feb.onnx.part").exists()

    # Cancel cleanup
    cancel_ev = threading.Event()
    cancel_ev.set()
    with pytest.raises(MatteCancelledError):
        ensure_hand_models(
            cancel_event=cancel_ev,
            opener=lambda u: _FakeChunkedResponse(palm_bytes if "palm" in u else hp_bytes),
        )

    # Synthetic download without SHA verification (simulating custom/test opener)
    progress: list[tuple[int, int]] = []
    palm_p, hp_p = ensure_hand_models(
        on_progress=lambda dl, tot: progress.append((dl, tot)),
        opener=lambda u: _FakeChunkedResponse(palm_bytes if "palm" in u else hp_bytes, chunk_limit=4096),
    )
    assert palm_p.is_file() and palm_p.read_bytes() == palm_bytes
    assert hp_p.is_file() and hp_p.read_bytes() == hp_bytes
    assert not palm_p.with_suffix(".onnx.part").exists()
    assert not hp_p.with_suffix(".onnx.part").exists()
    assert progress and progress[-1][0] == len(palm_bytes) + len(hp_bytes)

    # Env override resolves custom paths directly
    custom_palm = tmp_path / "custom_palm.onnx"
    custom_hp = tmp_path / "custom_hp.onnx"
    custom_palm.write_bytes(b"p")
    custom_hp.write_bytes(b"h")
    monkeypatch.setenv("LAYERCUT_PALM_MODEL_PATH", str(custom_palm))
    monkeypatch.setenv("LAYERCUT_HANDPOSE_MODEL_PATH", str(custom_hp))
    p2, h2 = ensure_hand_models()
    assert p2 == custom_palm
    assert h2 == custom_hp


def test_full_range_matte_parity_and_still_image_duration_safety(
    tmp_path: Path,
    make_png_image,
) -> None:
    # Safeguard #3: Full-range yuvj420p matte decodes exact 0 and 255 in ProxyDecoder.
    matte_mp4 = tmp_path / "full_range_matte.mp4"
    gray = np.zeros((180, 320), dtype=np.uint8)
    gray[:, 160:] = 255
    write_grayscale_mp4(matte_mp4, [gray, gray], fps=30.0)

    decoder = ProxyDecoder(max_height=540, use_disk_cache=False)
    try:
        decoded_matte = decoder.decode_matte_frame(matte_mp4, 0.0, is_image=False)
        assert decoded_matte is not None
        assert decoded_matte.shape == (180, 320)
        assert int(decoded_matte[90, 20]) == 0
        assert int(decoded_matte[90, 300]) == 255

        # Safeguard #4: Still-image PNG matte remains valid across entire clip duration.
        still_src = make_png_image("person.png", "#22AA66", width=320, height=180)
        still_matte = write_grayscale_png(tmp_path / "still_matte.png", gray)
        project = Project(
            resolution=ResolutionPreset.HD_720P,
            fps=30,
            tracks=[
                Track(
                    name="V1",
                    kind=TrackKind.VIDEO,
                    clips=[
                        Clip(
                            source_path=str(still_src),
                            timeline_start=0.0,
                            duration=3.0,
                            cutout=CutoutEffect(
                                enabled=True,
                                remove_background=True,
                                matte_path=str(still_matte),
                            ),
                        )
                    ],
                )
            ],
        )
        for ts in (0.2, 1.5, 2.8):
            layers = decoder.decode_project_layers(project, ts)
            assert len(layers) == 1
            assert layers[0].matte is not None
            assert int(layers[0].matte[90, 20]) == 0
            assert int(layers[0].matte[90, 300]) == 255
    finally:
        decoder.close()


def test_rvm_engine_directml_and_rotated_phone_clip_and_still(
    tmp_path: Path,
    make_png_image,
) -> None:
    ort = pytest.importorskip("onnxruntime")
    model_path = tmp_path / "mini_rvm.onnx"
    model_path.write_bytes(_build_minimal_rvm_signature_onnx())

    engine = RvmOnnxMatteEngine(model_path=model_path, prefer_directml=True)
    assert isinstance(engine, MatteEngine)

    # Create a 320x180 white-on-right/black-on-left video tagged -90 deg (upright 180x320).
    ffmpeg = find_ffmpeg()
    raw_mp4 = tmp_path / "raw_rot.mp4"
    rot_mp4 = tmp_path / "rot_phone.mp4"
    subprocess.run(
        [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:r=30:d=0.4,drawbox=x=160:y=0:w=160:h=180:color=white@1:t=fill",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "10",
            "-pix_fmt",
            "yuv420p",
            str(raw_mp4),
        ],
        check=True,
        capture_output=True,
        creationflags=subprocess_creationflags(),
    )
    subprocess.run(
        [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-display_rotation:v:0",
            "-90",
            "-i",
            str(raw_mp4),
            "-c",
            "copy",
            str(rot_mp4),
        ],
        check=True,
        capture_output=True,
        creationflags=subprocess_creationflags(),
    )

    info = probe_media(rot_mp4)
    assert (info.width, info.height) == (180, 320)

    out_matte = tmp_path / "rot_matte.mp4"
    progress_updates: list[MatteProgress] = []
    res = engine.generate_matte(
        rot_mp4,
        out_matte,
        media_info=info,
        on_progress=progress_updates.append,
    )
    assert res == out_matte and out_matte.is_file()
    if "DmlExecutionProvider" in ort.get_available_providers():
        assert engine.active_provider_label == "GPU (DirectML)"
    assert progress_updates and progress_updates[-1].fraction == pytest.approx(1.0)

    m_info = probe_media(out_matte)
    assert (m_info.width, m_info.height) == (180, 320)

    # Also test still image generation -> lossless .png matte.
    still_path = make_png_image("still_subj.png", "#FFFFFF", width=200, height=120)
    still_info = probe_media(still_path)
    out_still_matte = tmp_path / "still_matte.png"
    engine.generate_matte(still_path, out_still_matte, media_info=still_info)
    assert out_still_matte.is_file()
    with av.open(str(out_still_matte)) as container:
        arr = next(container.decode(video=0)).to_ndarray(format="gray")
    assert arr.shape == (120, 200)
    assert int(arr[60, 100]) == 255


def test_rvm_engine_vfr_burst_pts_windows_part_cleanup_and_dml_fallback_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ort = pytest.importorskip("onnxruntime")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    from fractions import Fraction

    model_path = tmp_path / "mini_rvm.onnx"
    model_path.write_bytes(_build_minimal_rvm_signature_onnx())

    # 1) Create a synthetic VFR clip with duplicate initial PTS and 60-120fps bursts.
    vfr_mp4 = tmp_path / "vfr_burst.mp4"
    tb = Fraction(1, 1000)
    with av.open(str(vfr_mp4), mode="w") as c:
        s = c.add_stream("libx264", rate=Fraction(28, 1))
        s.width = 160
        s.height = 120
        s.pix_fmt = "yuv420p"
        s.time_base = tb
        s.codec_context.time_base = tb
        vfr_times_ms = [0, 0, 50, 100, 140, 180, 220, 250] + [250 + i * 8 for i in range(1, 30)]
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        img[20:100, 40:120] = 255
        last_pts = -1
        for ms in vfr_times_ms:
            pts = ms if ms > last_pts else last_pts + 1
            last_pts = pts
            vf = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p")
            vf.pts = pts
            vf.time_base = tb
            for pkt in s.encode(vf):
                c.mux(pkt)
        for pkt in s.encode(None):
            c.mux(pkt)

    engine = RvmOnnxMatteEngine(model_path=model_path, prefer_directml=False)
    out_matte = tmp_path / "vfr_matte.mp4"
    res = engine.generate_matte(vfr_mp4, out_matte)
    assert res == out_matte and out_matte.is_file()
    with av.open(str(out_matte)) as mc:
        decoded_frames = list(mc.decode(video=0))
    assert len(decoded_frames) == len(vfr_times_ms)

    # 2) Mid-clip failure after out_container opens must raise the real AiError (not WinError 32)
    #    and must never leave a .part.mp4 file behind on Windows.
    fail_engine = RvmOnnxMatteEngine(model_path=model_path, prefer_directml=False)
    orig_run_step = fail_engine._run_step
    step_calls = {"n": 0}

    def _fail_at_frame_5(src_tensor, states, ds_arr):
        step_calls["n"] += 1
        if step_calls["n"] == 5:
            raise RuntimeError("injected frame-5 failure")
        return orig_run_step(src_tensor, states, ds_arr)

    monkeypatch.setattr(fail_engine, "_run_step", _fail_at_frame_5)
    fail_out = tmp_path / "fail_mid.mp4"
    with pytest.raises(RuntimeError, match="injected frame-5 failure"):
        fail_engine.generate_matte(vfr_mp4, fail_out)
    assert not fail_out.exists()
    assert not fail_out.with_name(f"{fail_out.stem}.part{fail_out.suffix}").exists()

    # 3) DirectML session.run() failure falls back cleanly to CPU and logs traceback to ai_cutout.log.
    fallback_engine = RvmOnnxMatteEngine(model_path=model_path, prefer_directml=True)

    class _DmlRunFailSession:
        def get_providers(self):
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

        def run(self, *_args, **_kwargs):
            raise RuntimeError("DirectML Resize op failure")

    orig_create = fallback_engine._create_session

    def _patched_create(*, force_cpu: bool = False):
        if not force_cpu:
            fallback_engine._provider_label = "GPU (DirectML)"
            return _DmlRunFailSession()
        return orig_create(force_cpu=True)

    monkeypatch.setattr(fallback_engine, "_create_session", _patched_create)
    fallback_out = tmp_path / "dml_fallback_matte.mp4"
    fallback_engine.generate_matte(vfr_mp4, fallback_out)
    assert fallback_out.is_file()
    assert fallback_engine.active_provider_label == "CPU"
    log_file = tmp_path / "localappdata" / "LayerCut" / "logs" / "ai_cutout.log"
    assert log_file.is_file()
    log_text = log_file.read_text(encoding="utf-8")
    assert "DirectML Resize op failure" in log_text
    assert ort is not None
