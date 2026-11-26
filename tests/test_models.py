"""Unit tests for core timeline models, JSON round-trips, and architecture boundaries."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from layercut.core.models import (
    SCHEMA_VERSION,
    BlendMode,
    Clip,
    Project,
    ResolutionPreset,
    Track,
    TrackKind,
    Transform,
)


def test_project_json_round_trip(tmp_path: Path) -> None:
    project = Project(
        name="RoundTrip Demo",
        resolution=ResolutionPreset.FHD_1080P,
        fps=60,
        tracks=[
            Track(
                id="track-v1",
                name="V1",
                kind=TrackKind.VIDEO,
                visible=True,
                muted=False,
                clips=[
                    Clip(
                        id="clip-1",
                        source_path="media/base.mp4",
                        timeline_start=0.5,
                        duration=3.25,
                        source_in=1.0,
                        opacity=0.85,
                        blend_mode=BlendMode.SCREEN,
                        transform=Transform(scale=0.75, offset_x=120.0, offset_y=-45.5),
                        has_audio=True,
                        volume=0.9,
                        muted=False,
                    )
                ],
            ),
            Track(
                id="track-a1",
                name="A1",
                kind=TrackKind.AUDIO,
                muted=True,
                clips=[
                    Clip(
                        id="clip-2",
                        source_path="media/music.wav",
                        timeline_start=0.0,
                        duration=5.0,
                        source_in=0.25,
                        has_audio=True,
                        volume=0.5,
                    )
                ],
            ),
        ],
    )

    out_file = tmp_path / "demo.lcut.json"
    project.save_json(out_file)

    raw = json.loads(out_file.read_text(encoding="utf-8"))
    assert raw["schema_version"] == SCHEMA_VERSION

    loaded = Project.load_json(out_file)
    assert loaded == project
    assert loaded.resolution.dimensions == (1920, 1080)
    assert loaded.resolution.is_portrait is False
    assert loaded.duration == pytest.approx(5.0)


@pytest.mark.parametrize(
    ("preset", "raw_val", "expected_dims", "expected_portrait"),
    [
        (ResolutionPreset.HD_720P, "720p", (1280, 720), False),
        (ResolutionPreset.FHD_1080P, "1080p", (1920, 1080), False),
        (ResolutionPreset.HD_720P_9X16, "720p_9x16", (720, 1280), True),
        (ResolutionPreset.FHD_1080P_9X16, "1080p_9x16", (1080, 1920), True),
    ],
)
def test_resolution_presets_9x16_and_m1_backwards_compat(
    preset: ResolutionPreset,
    raw_val: str,
    expected_dims: tuple[int, int],
    expected_portrait: bool,
    tmp_path: Path,
) -> None:
    assert preset.value == raw_val
    assert preset.dimensions == expected_dims
    assert (preset.width, preset.height) == expected_dims
    assert preset.is_portrait is expected_portrait

    # Load a Milestone-1-style JSON payload (without newer optional fields or with 9:16 preset).
    payload = {
        "schema_version": SCHEMA_VERSION,
        "name": "Compat Check",
        "resolution": raw_val,
        "fps": 30,
        "tracks": [
            {
                "name": "V1",
                "kind": "video",
                "clips": [{"source_path": "clip.mp4", "timeline_start": 0.0, "duration": 2.0}],
            }
        ],
    }
    json_path = tmp_path / f"{raw_val}.lcut.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = Project.load_json(json_path)
    assert loaded.resolution is preset
    assert loaded.resolution.dimensions == expected_dims


def test_project_rejects_bad_schema_version(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.lcut.json"
    bad_file.write_text(json.dumps({"schema_version": 999, "name": "Old"}), encoding="utf-8")

    with pytest.raises(ValueError, match="schema_version"):
        Project.load_json(bad_file)


def test_model_validation_constraints() -> None:
    with pytest.raises(ValueError, match="opacity"):
        Clip(source_path="a.mp4", opacity=1.2)

    with pytest.raises(ValueError, match="duration"):
        Clip(source_path="a.mp4", duration=0.0)

    with pytest.raises(ValueError, match="scale"):
        Transform(scale=0.0)

    with pytest.raises(ValueError, match="fps"):
        Project(fps=24)

    with pytest.raises(ValueError, match="video tracks"):
        Project(
            tracks=[Track(name=f"V{i}", kind=TrackKind.VIDEO) for i in range(1, 6)]
        )

    with pytest.raises(ValueError, match="audio tracks"):
        Project(
            tracks=[Track(name=f"A{i}", kind=TrackKind.AUDIO) for i in range(1, 4)]
        )


def test_core_and_render_never_import_pyside6() -> None:
    check_code = (
        "import sys; "
        "import layercut.paths, layercut.core.models, layercut.core.media_probe, "
        "layercut.core.editing, layercut.render.ffmpeg_builder, layercut.render.exporter, "
        "layercut.preview.waveform; "
        "assert 'PySide6' not in sys.modules, 'PySide6 imported in core/render/waveform!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
