"""High-fidelity in-memory preprocessing for archival scans (TIFF, JPG, PNG, WebP, PDF)."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

PagePrepStatus = Literal["ok", "corrupt", "skipped_spine"]


@dataclass
class PreprocessedPage:
    status: PagePrepStatus
    width: int = 0
    height: int = 0
    has_vertical_margin: int = 0
    image: Image.Image | None = None  # Preprocessed RGB image resized to profile budget
    raw_trimmed_rgb: Image.Image | None = None  # Full-res trimmed RGB image (for crops/verify)
    error_msg: str | None = None


def load_frame_rgb(full_path: str | Path, frame_idx: int = 0) -> Image.Image:
    """Decode an image or PDF page strictly in memory and return an RGB PIL.Image."""
    path = Path(full_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(path))
        try:
            if frame_idx < 0 or frame_idx >= len(pdf):
                raise ValueError(f"PDF frame_idx {frame_idx} out of range (pages={len(pdf)})")
            page = pdf[frame_idx]
            try:
                bitmap = page.render(scale=3.0)  # ~216 DPI crisp cursive rendering
                pil_img = bitmap.to_pil()
            finally:
                page.close()
            return pil_img.convert("RGB")
        finally:
            pdf.close()

    with Image.open(path) as im:
        if frame_idx > 0:
            im.seek(frame_idx)
        im.load()
        # Handle EXIF orientation if present on JPEGs
        im = ImageOps.exif_transpose(im)
        # Convert palette (mode='P'), 16-bit grayscale, LA, RGBA, CMYK cleanly to RGB
        if im.mode != "RGB":
            im = im.convert("RGB")
        else:
            im = im.copy()
        return im


def is_spine_scan(width: int, height: int) -> bool:
    """Detect extreme narrow book-spine or edge scans (e.g. 519x4342)."""
    if width <= 0 or height <= 0:
        return True
    short_side = min(width, height)
    long_side = max(width, height)
    return short_side < 650 and (long_side / short_side) > 5.0


def trim_dark_scanner_borders(rgb: np.ndarray) -> np.ndarray:
    """Conservatively trim outer black scanner matte borders (max 10% per side, 2% safety margin)."""
    h, w = rgb.shape[:2]
    if h < 100 or w < 100:
        return rgb

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    max_trim_y = int(h * 0.10)
    max_trim_x = int(w * 0.10)
    safety_y = int(h * 0.02)
    safety_x = int(w * 0.02)

    # Compute 85th percentile brightness along outer bands
    row_p85 = np.percentile(gray, 85, axis=1)
    col_p85 = np.percentile(gray, 85, axis=0)

    top = 0
    while top < max_trim_y and row_p85[top] < 45:
        top += 1
    bottom = h
    while (h - bottom) < max_trim_y and row_p85[bottom - 1] < 45:
        bottom -= 1
    left = 0
    while left < max_trim_x and col_p85[left] < 45:
        left += 1
    right = w
    while (w - right) < max_trim_x and col_p85[right - 1] < 45:
        right -= 1

    # Pull back by 2% safety margin so left-margin sumillas are never clipped
    top = max(0, top - safety_y)
    bottom = min(h, bottom + safety_y)
    left = max(0, left - safety_x)
    right = min(w, right + safety_x)

    if bottom - top < int(h * 0.75) or right - left < int(w * 0.75):
        return rgb
    return rgb[top:bottom, left:right]


def apply_gentle_clahe(rgb: np.ndarray) -> np.ndarray:
    """Apply gentle grayscale CLAHE (clipLimit=2.0, tileGridSize=(8,8)) and return RGB uint8."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def detect_vertical_left_margin(rgb: np.ndarray) -> int:
    """Detect 90°-rotated vertical handwritten annotations in the left-margin writing band.

    Skips outer black scanner borders and stacked book-page gutters (e.g. .tif scans) by
    locating the left paper edge and checking for an outer gutter before measuring Sobel
    vertical-vs-horizontal gradient energy and ink density inside the margin writing band.
    """
    h, w = rgb.shape[:2]
    if h < 200 or w < 200:
        return 0

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    y0, y1 = int(0.32 * h), int(0.92 * h)

    # 1. Locate left paper edge (past black scanner matte border)
    col_med = np.median(gray[int(0.20 * h) : int(0.85 * h), : int(0.25 * w)], axis=0)
    bright_cols = np.where(col_med > 90)[0]
    paper_start = int(bright_cols[0]) if len(bright_cols) > 0 else 0

    # 2. Check whether the outer strip [0.02W .. 0.18W] contains a stacked book-page gutter (|||||)
    outer_x0 = max(paper_start, int(0.02 * w))
    outer_x1 = int(0.18 * w)
    has_outer_gutter = False
    if outer_x1 - outer_x0 >= 16:
        outer_roi = gray[y0:y1, outer_x0:outer_x1]
        outer_dark_frac = float(np.mean(col_med[outer_x0:outer_x1] < 150))
        ogx = np.abs(cv2.Sobel(outer_roi, cv2.CV_32F, 1, 0, ksize=3))
        ogy = np.abs(cv2.Sobel(outer_roi, cv2.CV_32F, 0, 1, ksize=3))
        outer_ratio = float(np.mean(ogx) / (np.mean(ogy) + 1e-6))
        if outer_dark_frac > 0.15 or outer_ratio > 1.12:
            has_outer_gutter = True

    # 3. Select the actual left-margin writing band (past gutter on book scans, just inside paper edge otherwise)
    if has_outer_gutter:
        x0 = max(paper_start + int(0.03 * w), int(0.19 * w))
        x1 = min(int(0.35 * w), x0 + int(0.14 * w))
    else:
        x0 = paper_start + int(0.03 * w)
        x1 = min(int(0.28 * w), x0 + int(0.16 * w))

    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return 0

    paper_mask = roi > 60
    if int(np.sum(paper_mask)) < roi.size * 0.25:
        return 0

    med = float(np.median(roi[paper_mask]))
    ink_mask = (roi < (med - 35.0)) & paper_mask
    ink_density = float(np.mean(ink_mask))

    gx = np.abs(cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3))
    mean_gx = float(np.mean(gx[paper_mask]))
    mean_gy = float(np.mean(gy[paper_mask]))
    grad_ratio = mean_gx / (mean_gy + 1e-6)

    # Also measure gradient direction specifically on dilated ink strokes (filters faint ruled paper lines)
    ink_dil = cv2.dilate(ink_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ink_grad_ratio = (
        float(np.mean(gx[ink_dil]) / (np.mean(gy[ink_dil]) + 1e-6)) if np.any(ink_dil) else 0.0
    )

    # Vertical notes span a substantial vertical fraction of the left margin
    y_bins = np.array_split(ink_mask, 16, axis=0)
    active_bins = sum(1 for b in y_bins if float(np.mean(b)) > 0.03)

    if (
        ink_density >= 0.085
        and grad_ratio >= 1.12
        and ink_grad_ratio >= 1.15
        and mean_gx >= 6.0
        and active_bins >= 10
    ):
        return 1
    return 0


def resize_to_pixel_budget(img: Image.Image, max_pixels: int, align: int = 28) -> Image.Image:
    """Resize image to fit within max_pixels while preserving aspect ratio and snapping to multiples of 28."""
    w, h = img.size
    if w <= 0 or h <= 0:
        return img
    cur_pixels = w * h
    if cur_pixels > max_pixels:
        scale = math.sqrt(max_pixels / float(cur_pixels))
        new_w = max(align, int((w * scale) // align) * align)
        new_h = max(align, int((h * scale) // align) * align)
    else:
        new_w = max(align, int(round(w / align)) * align)
        new_h = max(align, int(round(h / align)) * align)
        while new_w * new_h > max_pixels and new_w > align and new_h > align:
            new_w = max(align, new_w - align)
            new_h = max(align, new_h - align)

    if (new_w, new_h) == (w, h):
        return img
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def resize_max_dim(img: Image.Image, max_dim: int) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= max_dim or max_dim <= 0:
        return img
    scale = max_dim / float(longest)
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)


def crop_vertical_left_margin(img: Image.Image, enhance: bool = True) -> Image.Image:
    """Crop the left-margin writing band (past spine/punch gutter) and rotate 90° CW upright."""
    w, h = img.size
    crop = img.crop((int(0.14 * w), int(0.04 * h), int(0.36 * w), int(0.98 * h)))
    # PIL ROTATE_270 rotates 90 degrees clockwise (bottom-to-top vertical text -> left-to-right upright)
    upright = crop.transpose(Image.Transpose.ROTATE_270)
    if enhance:
        arr = apply_gentle_clahe(np.array(upright.convert("RGB")))
        return Image.fromarray(arr, mode="RGB")
    return upright


def preprocess_page_for_vlm(
    full_path: str | Path,
    *,
    frame_idx: int = 0,
    max_pixels: int = 1960 * 2688,
    keep_full_res: bool = False,
) -> PreprocessedPage:
    """Load, validate, border-trim, CLAHE-enhance, detect vertical margin, and resize strictly in memory."""
    try:
        pil_rgb = load_frame_rgb(full_path, frame_idx=frame_idx)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return PreprocessedPage(status="corrupt", error_msg=f"{type(exc).__name__}: {exc}")

    orig_w, orig_h = pil_rgb.size
    if is_spine_scan(orig_w, orig_h):
        return PreprocessedPage(
            status="skipped_spine",
            width=orig_w,
            height=orig_h,
            error_msg=f"Spine/edge scan skipped ({orig_w}x{orig_h})",
        )

    rgb_np = np.array(pil_rgb)
    # Detect vertical margin on original orientation before border trim alters ratios
    has_vmargin = detect_vertical_left_margin(rgb_np)
    trimmed_np = trim_dark_scanner_borders(rgb_np)
    clahe_np = apply_gentle_clahe(trimmed_np)

    vlm_img = resize_to_pixel_budget(Image.fromarray(clahe_np, mode="RGB"), max_pixels=max_pixels)
    full_res_img = Image.fromarray(trimmed_np, mode="RGB") if keep_full_res else None

    return PreprocessedPage(
        status="ok",
        width=orig_w,
        height=orig_h,
        has_vertical_margin=has_vmargin,
        image=vlm_img,
        raw_trimmed_rgb=full_res_img,
    )


def build_verification_crops(
    full_path: str | Path,
    *,
    frame_idx: int = 0,
    has_vertical_margin: bool = False,
    max_dim: int = 2400,
) -> dict[str, Image.Image]:
    """Generate Stage-3 overlapping full-resolution crops strictly in memory."""
    pil_rgb = load_frame_rgb(full_path, frame_idx=frame_idx)
    trimmed = Image.fromarray(trim_dark_scanner_borders(np.array(pil_rgb)), mode="RGB")
    w, h = trimmed.size

    top_crop = trimmed.crop((0, 0, w, int(0.58 * h)))
    bottom_crop = trimmed.crop((0, int(0.42 * h), w, h))
    left_crop = trimmed.crop((0, 0, int(0.28 * w), h))

    crops: dict[str, Image.Image] = {
        "top_58": resize_max_dim(Image.fromarray(apply_gentle_clahe(np.array(top_crop))), max_dim),
        "bottom_58": resize_max_dim(Image.fromarray(apply_gentle_clahe(np.array(bottom_crop))), max_dim),
        "left_margin": resize_max_dim(Image.fromarray(apply_gentle_clahe(np.array(left_crop))), max_dim),
    }
    if has_vertical_margin:
        v_crop = crop_vertical_left_margin(trimmed, enhance=True)
        crops["vertical_left_margin_cw90"] = resize_max_dim(v_crop, max_dim)
    return crops


def render_page_jpeg_bytes(
    full_path: str | Path,
    *,
    frame_idx: int = 0,
    enhance: bool = False,
    rotate: int = 0,
    max_dim: int = 2800,
    quality: int = 88,
) -> bytes:
    """Render any supported scan format directly to in-memory JPEG bytes (zero disk writes)."""
    img = load_frame_rgb(full_path, frame_idx=frame_idx)
    if enhance:
        img = Image.fromarray(apply_gentle_clahe(np.array(img)), mode="RGB")

    rot_norm = rotate % 360
    if rot_norm == 90:
        img = img.transpose(Image.Transpose.ROTATE_270)  # 90° clockwise
    elif rot_norm == 180:
        img = img.transpose(Image.Transpose.ROTATE_180)
    elif rot_norm == 270:
        img = img.transpose(Image.Transpose.ROTATE_90)  # 270° clockwise == 90° CCW
    elif rot_norm != 0:
        img = img.rotate(-rot_norm, expand=True)

    img = resize_max_dim(img, max_dim=max_dim)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()
