"""Tests for in-memory preprocessing, corrupt/spine guards, palette TIFFs, CLAHE, and vertical margin detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from archivos_search.preprocess import (
    apply_gentle_clahe,
    crop_vertical_left_margin,
    is_spine_scan,
    preprocess_page_for_vlm,
    trim_dark_scanner_borders,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def _find_real_file(pattern: str) -> Path:
    matches = list(DATA_DIR.rglob(pattern))
    assert matches, f"Expected real archive file matching {pattern} in {DATA_DIR}"
    return matches[0]


def test_synthetic_dark_border_trim_and_clahe():
    # White document with 6% black scanner border on each edge
    img = np.full((1000, 800, 3), 220, dtype=np.uint8)
    img[:60, :, :] = 10
    img[-60:, :, :] = 10
    img[:, :48, :] = 10
    img[:, -48:, :] = 10
    trimmed = trim_dark_scanner_borders(img)
    # Should trim outer border while keeping 2% safety margin (so smaller than original, > 85%)
    assert trimmed.shape[0] < 1000 and trimmed.shape[0] >= 880
    assert trimmed.shape[1] < 800 and trimmed.shape[1] >= 700

    clahe = apply_gentle_clahe(trimmed)
    assert clahe.shape == trimmed.shape
    assert clahe.dtype == np.uint8

    # Spine guard
    assert is_spine_scan(519, 4342) is True
    assert is_spine_scan(3035, 4188) is False


def test_crop_vertical_left_margin_rotates_90_cw():
    # Vertical tall canvas (w=400, h=1000); cropping left 22% (w=88, h=930) and rotating 90° CW
    # yields landscape image (w=930, h=88) with bottom-left pixel moving to top-left!
    arr = np.full((1000, 400, 3), 240, dtype=np.uint8)
    # Put a dark marker near bottom of left-margin writing band (y=900, x=60..110)
    arr[880:940, 60:110, :] = 20
    im = Image.fromarray(arr, mode="RGB")
    rot = crop_vertical_left_margin(im, enhance=False)
    assert rot.size[0] > rot.size[1]
    rot_np = np.array(rot)
    # After 90° CW rotation, bottom of original left margin is now on the LEFT side (small x)!
    left_quarter_mean = float(rot_np[:, : rot_np.shape[1] // 4].mean())
    right_quarter_mean = float(rot_np[:, -rot_np.shape[1] // 4 :].mean())
    assert left_quarter_mean < right_quarter_mean


@pytest.mark.skipif(not DATA_DIR.exists(), reason="Real ./data archive not present")
def test_real_corrupt_tiff_handled_gracefully():
    corrupt_path = _find_real_file("*_00545.tif")
    prep = preprocess_page_for_vlm(corrupt_path)
    assert prep.status == "corrupt"
    assert prep.image is None
    assert prep.error_msg


@pytest.mark.skipif(not DATA_DIR.exists(), reason="Real ./data archive not present")
def test_real_spine_scan_skipped():
    spine_path = _find_real_file("oficialia_civil_0003.jpg")
    prep = preprocess_page_for_vlm(spine_path)
    assert prep.status == "skipped_spine"
    assert prep.width == 519 and prep.height == 4342
    assert prep.image is None


@pytest.mark.skipif(not DATA_DIR.exists(), reason="Real ./data archive not present")
def test_real_palette_tiff_and_vertical_margin_detection():
    tif_path = _find_real_file("*_00009.tif")
    prep = preprocess_page_for_vlm(tif_path, max_pixels=1008 * 1344, keep_full_res=True)
    assert prep.status == "ok"
    assert prep.width == 2613 and prep.height == 3290
    assert prep.has_vertical_margin == 1
    assert prep.image is not None and prep.image.mode == "RGB"
    assert prep.image.size[0] % 28 == 0 and prep.image.size[1] % 28 == 0
    assert prep.image.size[0] * prep.image.size[1] <= 1008 * 1344
    assert prep.raw_trimmed_rgb is not None


@pytest.mark.skipif(not DATA_DIR.exists(), reason="Real ./data archive not present")
def test_real_rgb_jpg_preprocessing():
    jpg_path = _find_real_file("oficialia_civil_0041.jpg")
    prep = preprocess_page_for_vlm(jpg_path, max_pixels=1960 * 2688)
    assert prep.status == "ok"
    assert prep.image is not None and prep.image.mode == "RGB"
    assert prep.has_vertical_margin == 0
    assert prep.image.size[0] % 28 == 0 and prep.image.size[1] % 28 == 0
    assert prep.image.size[0] * prep.image.size[1] <= 1960 * 2688


@pytest.mark.skipif(not DATA_DIR.exists(), reason="Real ./data archive not present")
def test_vertical_margin_low_false_positive_rate_on_real_tifs():
    from archivos_search.discovery import discover_archive
    from archivos_search.preprocess import detect_vertical_left_margin, load_frame_rgb

    # Known true positive (1959 vertical divorce note) and known normal pages (must be 0)
    assert detect_vertical_left_margin(np.array(load_frame_rgb(_find_real_file("*_00009.tif")))) == 1
    for neg_pat in ("*_00020.tif", "*_00102.tif", "*_00322.tif", "oficialia_civil_0041.jpg"):
        assert detect_vertical_left_margin(np.array(load_frame_rgb(_find_real_file(neg_pat)))) == 0, neg_pat

    # Fewer than 20% of the first 25 TIFFs in book 1702019 should be flagged
    first_25_tifs = [p for p in discover_archive(DATA_DIR) if p.book_id == "1702019"][:25]
    flagged = 0
    for p in first_25_tifs:
        try:
            rgb = np.array(load_frame_rgb(DATA_DIR / p.rel_path))
        except Exception:
            continue
        flagged += detect_vertical_left_margin(rgb)
    assert flagged / len(first_25_tifs) < 0.20, f"Too many vertical-margin flags: {flagged}/25"
