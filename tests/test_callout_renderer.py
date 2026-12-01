"""Unit tests for Qt QPainter callout rasterizer, LRU cache, and PNG export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import QFontDatabase

from layercut.core.models import (
    CalloutStyle,
    CanvasCallout,
    Project,
    ResolutionPreset,
    TextAlign,
    Track,
    TrackKind,
)
from layercut.paths import fonts_dir
from layercut.preview.callout_renderer import (
    build_callout_layer_frames,
    curated_font_choices,
    export_callout_pngs,
    import_custom_font,
    installed_font_families,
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


def test_multiline_text_styles_emoji_and_distinct_renders() -> None:
    text_styles = (
        CalloutStyle.TEXT_CLEAN,
        CalloutStyle.TEXT_OUTLINE,
        CalloutStyle.TEXT_BOX,
        CalloutStyle.TEXT_NEON,
    )
    rendered: dict[CalloutStyle, np.ndarray] = {}
    for st in text_styles:
        c = CanvasCallout(
            id=f"ml-{st.value}",
            text="Montréal\nEn Direct 🎬",
            style=st,
            color="#22d3ee" if st is CalloutStyle.TEXT_NEON else "#1e293b",
            text_color="#ffffff",
            font_size=48,
            stroke_width=6 if st is CalloutStyle.TEXT_OUTLINE else 0,
            bg_opacity=0.65,
        )
        arr = render_callout_rgba(c)
        assert arr.dtype == np.uint8 and arr.ndim == 3 and arr.shape[2] == 4
        h, w, _ = arr.shape
        assert w % 2 == 0 and h % 2 == 0
        assert arr[0, 0, 3] == 0
        assert int(arr[..., 3].max()) >= 220

        single = render_callout_rgba(
            CanvasCallout(
                text="Montréal",
                style=st,
                color=c.color,
                text_color=c.text_color,
                font_size=48,
                stroke_width=c.stroke_width,
                bg_opacity=c.bg_opacity,
            )
        )
        assert h > single.shape[0] + 20

        # Color emoji via drawText preserves chromatic pixels when text_color is white
        opaque = arr[..., 3] > 180
        rgb = arr[..., :3].astype(np.int32)
        if st in (CalloutStyle.TEXT_CLEAN, CalloutStyle.TEXT_OUTLINE):
            chroma = (rgb.max(axis=-1) - rgb.min(axis=-1)) > 35
            assert int((opaque & chroma).sum()) > 50

        rendered[st] = arr

    # All 4 text styles produce distinct renders
    styles_list = list(text_styles)
    for i in range(len(styles_list)):
        for j in range(i + 1, len(styles_list)):
            a, b = rendered[styles_list[i]], rendered[styles_list[j]]
            assert a.shape != b.shape or not np.array_equal(a, b)


def test_font_family_switching_lru_cache_and_legacy_bg_opacity_isolation() -> None:
    fams = set(QFontDatabase.families())
    if not {"Segoe UI", "Impact", "Consolas", "Georgia"}.issubset(fams):
        pytest.skip("Required Windows font families unavailable in this Qt platform")

    base_segoe = CanvasCallout(
        text="LayerCut Title",
        style=CalloutStyle.TEXT_CLEAN,
        font_family="Segoe UI",
        font_size=56,
    )
    same_segoe = CanvasCallout(
        id="other-id",
        text="LayerCut Title",
        style=CalloutStyle.TEXT_CLEAN,
        font_family="Segoe UI",
        font_size=56,
    )
    impact = CanvasCallout(
        text="LayerCut Title",
        style=CalloutStyle.TEXT_CLEAN,
        font_family="Impact",
        font_size=56,
    )
    consolas = CanvasCallout(
        text="LayerCut Title",
        style=CalloutStyle.TEXT_CLEAN,
        font_family="Consolas",
        font_size=56,
    )
    georgia = CanvasCallout(
        text="LayerCut Title",
        style=CalloutStyle.TEXT_CLEAN,
        font_family="Georgia",
        font_size=56,
    )

    arr_s1 = render_callout_rgba(base_segoe)
    arr_s2 = render_callout_rgba(same_segoe)
    arr_imp = render_callout_rgba(impact)
    arr_con = render_callout_rgba(consolas)
    arr_geo = render_callout_rgba(georgia)
    assert arr_s1 is arr_s2
    assert arr_imp is not arr_s1
    assert arr_s1.shape != arr_imp.shape or int((arr_s1 != arr_imp).any(axis=-1).sum()) > 500
    assert arr_con.shape != arr_geo.shape or int((arr_con != arr_geo).any(axis=-1).sum()) > 500

    # bg_opacity alters TEXT_BOX but leaves PIN_BADGE / STORY_PILL / POINTER_TAG 100% unchanged
    box_lo = render_callout_rgba(CanvasCallout(text="Sub", style=CalloutStyle.TEXT_BOX, bg_opacity=0.25))
    box_hi = render_callout_rgba(CanvasCallout(text="Sub", style=CalloutStyle.TEXT_BOX, bg_opacity=0.95))
    assert not np.array_equal(box_lo, box_hi)

    for legacy_style in (CalloutStyle.PIN_BADGE, CalloutStyle.STORY_PILL, CalloutStyle.POINTER_TAG):
        a = render_callout_rgba(CanvasCallout(text="Pin", style=legacy_style, bg_opacity=0.1))
        b = render_callout_rgba(CanvasCallout(text="Pin", style=legacy_style, bg_opacity=0.95))
        np.testing.assert_array_equal(a, b)


def test_stroke_behind_fill_alignment_italic_and_large_neon_no_clipping() -> None:
    outlined = CanvasCallout(
        text="BOLD",
        style=CalloutStyle.TEXT_OUTLINE,
        font_family="Impact" if "Impact" in set(QFontDatabase.families()) else "Segoe UI",
        font_size=72,
        text_color="#ffffff",
        stroke_color="#ff0000",
        stroke_width=8,
        shadow_enabled=False,
    )
    arr = render_callout_rgba(outlined)
    alpha = arr[..., 3]
    # Zero clipping on all 4 outer edges
    assert not alpha[0, :].any() and not alpha[-1, :].any()
    assert not alpha[:, 0].any() and not alpha[:, -1].any()

    # Both opaque red stroke pixels and opaque white glyph interior pixels exist
    red_px = (arr[..., 0] > 220) & (arr[..., 1] < 35) & (arr[..., 2] < 35) & (alpha > 220)
    white_px = (arr[..., 0] > 235) & (arr[..., 1] > 235) & (arr[..., 2] > 235) & (alpha > 220)
    assert int(red_px.sum()) > 800
    assert int(white_px.sum()) > 1500

    # Large 180px neon title: vibrant halo + white core + zero border clipping
    neon = CanvasCallout(
        text="NEON",
        style=CalloutStyle.TEXT_NEON,
        color="#00f5ff",
        text_color="#ffffff",
        font_size=180,
        shadow_enabled=False,
    )
    neon_arr = render_callout_rgba(neon)
    na = neon_arr[..., 3]
    assert not na[0, :].any() and not na[-1, :].any()
    assert not na[:, 0].any() and not na[:, -1].any()
    cyan_glow = (neon_arr[..., 2] > 180) & (neon_arr[..., 0] < 90) & (na > 15) & (na < 245)
    assert int(cyan_glow.sum()) > 5000

    # Italic overhang does not clip
    italic_arr = render_callout_rgba(
        CanvasCallout(
            text="fjord Ágy",
            style=CalloutStyle.TEXT_CLEAN,
            font_family="Georgia",
            font_size=64,
            italic=True,
        )
    )
    ia = italic_arr[..., 3]
    assert not ia[0, :].any() and not ia[-1, :].any()
    assert not ia[:, 0].any() and not ia[:, -1].any()

    # Alignment LEFT vs RIGHT shifts short second line substantially
    left_arr = render_callout_rgba(
        CanvasCallout(
            text="WWWWWWWW\nI",
            style=CalloutStyle.TEXT_CLEAN,
            font_size=48,
            align=TextAlign.LEFT,
            shadow_enabled=False,
        )
    )
    right_arr = render_callout_rgba(
        CanvasCallout(
            text="WWWWWWWW\nI",
            style=CalloutStyle.TEXT_CLEAN,
            font_size=48,
            align=TextAlign.RIGHT,
            shadow_enabled=False,
        )
    )
    assert left_arr.shape == right_arr.shape
    mid_y = left_arr.shape[0] // 2 + 6
    _, lx = np.where(left_arr[mid_y:, :, 3] > 128)
    _, rx = np.where(right_arr[mid_y:, :, 3] > 128)
    assert float(rx.mean()) - float(lx.mean()) > left_arr.shape[1] * 0.3

    # Letter spacing widens render
    sp0 = render_callout_rgba(CanvasCallout(text="SPACING", style=CalloutStyle.TEXT_CLEAN, font_size=40, letter_spacing=0.0))
    sp12 = render_callout_rgba(CanvasCallout(text="SPACING", style=CalloutStyle.TEXT_CLEAN, font_size=40, letter_spacing=12.0))
    assert sp12.shape[1] > sp0.shape[1] + 50


def test_curated_fonts_and_custom_font_import(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    choices = curated_font_choices()
    assert len(choices) >= 1
    if QFontDatabase.families():
        cats = {c.category for c in choices}
        assert len(cats) == 5

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localapp"))

    bad_font = tmp_path / "broken.ttf"
    bad_font.write_bytes(b"not a valid sfnt font")
    with pytest.raises(ValueError):
        import_custom_font(bad_font)

    win_fonts = Path(r"C:\Windows\Fonts")
    sample_ttf = next((win_fonts / name for name in ("consola.ttf", "arial.ttf", "georgia.ttf") if (win_fonts / name).is_file()), None)
    if sample_ttf is None:
        pytest.skip("No sample Windows .ttf font available")

    staged = tmp_path / "MyCustomTestFont.ttf"
    staged.write_bytes(sample_ttf.read_bytes())
    fam = import_custom_font(staged)
    assert fam
    copied = fonts_dir(ensure_exists=False) / "MyCustomTestFont.ttf"
    assert copied.is_file()
    assert fam in installed_font_families()


def test_animated_text_color_split_layer_and_export(tmp_path: Path) -> None:
    from layercut.core.models import TransformKeyframe
    from layercut.preview.callout_renderer import (
        export_callout_png_layers,
        render_callout_split_rgba,
    )

    static_c = CanvasCallout(
        id="c-stat",
        text="Static",
        timeline_start=0.0,
        duration=2.0,
        text_color="#ff0000",
    )
    anim_c = CanvasCallout(
        id="c-anim",
        text="COLOR 😀",
        timeline_start=0.0,
        duration=2.0,
        style=CalloutStyle.TEXT_OUTLINE,
        stroke_width=4,
        stroke_color="#000000",
        font_size=44,
        rotation_deg=25.0,
        keyframes=[
            TransformKeyframe(time_offset=0.0, rotation_deg=0.0, text_color="#ff0000"),
            TransformKeyframe(time_offset=2.0, rotation_deg=40.0, text_color="#00ff00"),
        ],
    )
    proj = Project(
        resolution=ResolutionPreset.HD_720P,
        tracks=[Track(name="V1", kind=TrackKind.VIDEO)],
        callouts=[static_c, anim_c],
    )

    # Static remains 1 layer; color-animated emits backdrop + pure-white tinted glyph mask at t=1.0
    frames = build_callout_layer_frames(proj, 1.0)
    assert len(frames) == 3
    assert frames[0].tint_rgba is None
    assert frames[1].tint_rgba is None
    assert frames[2].tint_rgba == pytest.approx((128.0 / 255.0, 128.0 / 255.0, 0.0, 1.0), abs=1e-3)
    assert frames[1].transform.rotation_deg == pytest.approx(20.0)
    assert frames[2].transform.rotation_deg == pytest.approx(20.0)

    backdrop_rgba, glyph_mask_rgba = render_callout_split_rgba(anim_c)
    assert backdrop_rgba.shape == glyph_mask_rgba.shape
    mask_alpha = glyph_mask_rgba[..., 3] > 0
    assert mask_alpha.any()
    assert np.all(glyph_mask_rgba[mask_alpha, :3] == 255)

    base_imgs, mask_imgs = export_callout_png_layers(proj, tmp_path / "split_pngs")
    assert set(base_imgs.keys()) == {"c-stat", "c-anim"}
    assert set(mask_imgs.keys()) == {"c-anim"}
    assert mask_imgs["c-anim"].is_file()
