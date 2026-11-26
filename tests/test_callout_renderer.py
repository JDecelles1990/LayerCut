"""Unit tests for Qt QPainter callout rasterizer, LRU cache, and PNG export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from layercut.core.models import (
    CalloutStyle,
    CanvasCallout,
    Project,
    ResolutionPreset,
    Track,
    TrackKind,
)
from layercut.preview.callout_renderer import (
    build_callout_layer_frames,
    export_callout_pngs,
    measure_callout_size,
    render_callout_rgba,
)


@pytest.mark.parametrize("style", list(CalloutStyle))
def test_render_callout_rgba_all_styles_antialiased_straight_alpha(style: CalloutStyle) -> None:
    callout = CanvasCallout(
        id=f"c-{style.value}",
        text="Montréal • 9:16",
        style=style,
        color="#f59e0b",
        text_color="#ffffff",
        font_size=28,
    )
    arr = render_callout_rgba(callout)
    assert arr.dtype == np.uint8
    assert arr.ndim == 3 and arr.shape[2] == 4
    h, w, _ = arr.shape
    assert w >= 80 and h >= 24
    assert w % 2 == 0 and h % 2 == 0
    assert measure_callout_size(callout) == (w, h)

    alpha = arr[..., 3]
    # Transparent outside margins, opaque core, and intermediate antialiased/shadow alpha values.
    assert alpha[0, 0] == 0
    assert int(alpha.max()) >= 220
    assert np.any((alpha > 0) & (alpha < 255))


def test_render_callout_lru_cache_and_export_pngs(tmp_path: Path) -> None:
    c1 = CanvasCallout(id="c1", text="Montréal • 9:16", style=CalloutStyle.PIN_BADGE)
    c2 = CanvasCallout(id="c2", text="Montréal • 9:16", style=CalloutStyle.PIN_BADGE)
    c3 = CanvasCallout(id="c3", text="Montréal • 9:16", style=CalloutStyle.STORY_PILL)

    arr1 = render_callout_rgba(c1)
    arr2 = render_callout_rgba(c2)
    arr3 = render_callout_rgba(c3)
    assert arr1 is arr2
    assert arr3 is not arr1
    assert arr1.flags.writeable is False

    project = Project(
        resolution=ResolutionPreset.HD_720P_9X16,
        fps=30,
        tracks=[Track(name="V1", kind=TrackKind.VIDEO)],
        callouts=[c1, c3],
    )
    layers = build_callout_layer_frames(project, 0.5)
    assert len(layers) == 2
    assert all(layer.fit_to_canvas is False for layer in layers)

    png_map = export_callout_pngs(project, tmp_path / "callouts")
    assert set(png_map.keys()) == {"c1", "c3"}
    for path in png_map.values():
        assert path.is_file() and path.stat().st_size > 100
