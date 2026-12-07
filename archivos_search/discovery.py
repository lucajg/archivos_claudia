"""Recursive archive discovery, Google Drive split-folder unification, natural sorting, and scan prioritization."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from archivos_search.config import SUPPORTED_DOC_EXTENSIONS

# Matches Google Drive zip/folder chunk suffixes such as "-20261206T234807Z-1-001"
GDRIVE_CHUNK_RE = re.compile(r"-\d{8}T\d{6}Z-\d+-\d+$", re.IGNORECASE)

# Matches trailing page counter and optional alphabetic sub-suffix (e.g. _00001-aa, _00545)
PAGE_NUM_RE = re.compile(r"^(?P<prefix>.*?)[_\-\s](?P<num>\d+)(?:-(?P<sub>[A-Za-z]+))?$")
BARE_NUM_RE = re.compile(r"^(?P<num>\d+)(?:-(?P<sub>[A-Za-z]+))?$")

IGNORED_FILENAMES = frozenset({"thumbs.db", ".ds_store", "desktop.ini", "evalaudit.log"})


@dataclass(frozen=True)
class DiscoveredPage:
    rel_path: str  # Always POSIX relative to data_dir
    frame_idx: int
    book_id: str
    seq_index: int
    page_num: int | None
    sub_suffix: str
    scan_priority: int


def strip_gdrive_suffix(segment: str) -> str:
    """Strip Google Drive chunk timestamps like '-20261206T234807Z-1-001'."""
    cleaned = GDRIVE_CHUNK_RE.sub("", segment).strip()
    return cleaned or segment


def parse_page_counter(filename: str) -> tuple[str, int | None, str]:
    """Return (series_prefix, page_num, sub_suffix) parsed from a filename."""
    stem = Path(filename).stem
    m = PAGE_NUM_RE.match(stem)
    if m:
        prefix = m.group("prefix").strip("_- ")
        return prefix, int(m.group("num")), (m.group("sub") or "").lower()
    m2 = BARE_NUM_RE.match(stem)
    if m2:
        return "", int(m2.group("num")), (m2.group("sub") or "").lower()
    # Fallback: last digit group anywhere in stem
    nums = list(re.finditer(r"\d+", stem))
    if nums:
        last = nums[-1]
        prefix = stem[: last.start()].strip("_- ")
        return prefix, int(last.group(0)), ""
    return stem, None, ""


def derive_canonical_book_id(rel_posix_path: str, filename_prefix: str) -> str:
    """Unify split Google Drive folders (e.g. 1702019-...-001/1702019) into one canonical book_id."""
    parts = Path(rel_posix_path).parts[:-1]  # parent directories only
    cleaned_parts: list[str] = []
    for part in parts:
        norm = strip_gdrive_suffix(part)
        if not cleaned_parts or cleaned_parts[-1].lower() != norm.lower():
            cleaned_parts.append(norm)
    if cleaned_parts:
        return "/".join(cleaned_parts)
    if filename_prefix:
        return filename_prefix
    return "default_book"


def _count_frames(full_path: Path) -> int:
    """Return number of frames for multi-page TIFFs or PDFs; returns 1 for normal or corrupt files."""
    ext = full_path.suffix.lower()
    if ext == ".pdf":
        try:
            import pypdfium2 as pdfium

            pdf = pdfium.PdfDocument(str(full_path))
            try:
                return max(1, len(pdf))
            finally:
                pdf.close()
        except Exception:
            return 1
    if ext in (".tif", ".tiff"):
        try:
            with Image.open(full_path) as im:
                return max(1, int(getattr(im, "n_frames", 1)))
        except Exception:
            # Corrupt TIFFs (e.g. 771-byte truncated file) still register as 1 page
            # so preprocessing/scanning marks them status='corrupt' explicitly.
            return 1
    return 1


def _natural_sort_key(item: dict) -> tuple:
    """Sort pages canonically: 00001-aa, 00001-ab, 00001, 00002, ..., 00545."""
    page_num = item["page_num"]
    sub = item["sub_suffix"]
    has_num = 0 if page_num is not None else 1
    # Front-matter sub-suffixes like 00001-aa / 00001-ab sort right before 00001
    sub_rank = 0 if sub else 1
    return (
        has_num,
        page_num if page_num is not None else 0,
        sub_rank,
        sub,
        item["filename"].lower(),
        item["frame_idx"],
        item["rel_path"],
    )


def discover_archive(data_dir: str | Path) -> list[DiscoveredPage]:
    """Recursively scan data_dir, unify split books, sort naturally, and assign scan priorities."""
    root = Path(data_dir).resolve()
    if not root.exists():
        return []

    raw_by_book: dict[str, list[dict]] = {}

    for dirpath, dirnames, filenames in os.walk(root):
        # Skip hidden directories in-place
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for fname in sorted(filenames):
            if fname.startswith(".") or fname.lower() in IGNORED_FILENAMES:
                continue
            ext = Path(fname).suffix.lower()
            if ext not in SUPPORTED_DOC_EXTENSIONS:
                continue

            full_path = Path(dirpath) / fname
            rel_posix = Path(os.path.relpath(full_path, root)).as_posix()
            prefix, page_num, sub_suffix = parse_page_counter(fname)
            book_id = derive_canonical_book_id(rel_posix, prefix)
            n_frames = _count_frames(full_path)

            for frame_idx in range(n_frames):
                raw_by_book.setdefault(book_id, []).append(
                    {
                        "rel_path": rel_posix,
                        "frame_idx": frame_idx,
                        "book_id": book_id,
                        "page_num": page_num,
                        "sub_suffix": sub_suffix,
                        "filename": fname,
                    }
                )

    discovered: list[DiscoveredPage] = []
    for book_id in sorted(raw_by_book.keys()):
        items = raw_by_book[book_id]
        items.sort(key=_natural_sort_key)
        total = len(items)
        # Prioritize first 4% (covers/front matter) and last 12% (back-of-book alphabetical indexes)
        front_cutoff = max(1, math.ceil(total * 0.04)) if total >= 5 else total
        back_start = total - max(1, math.ceil(total * 0.12)) if total >= 5 else 0

        for seq_idx, item in enumerate(items):
            priority = 10 if (seq_idx < front_cutoff or seq_idx >= back_start) else 50
            discovered.append(
                DiscoveredPage(
                    rel_path=item["rel_path"],
                    frame_idx=item["frame_idx"],
                    book_id=book_id,
                    seq_index=seq_idx,
                    page_num=item["page_num"],
                    sub_suffix=item["sub_suffix"],
                    scan_priority=priority,
                )
            )
    return discovered
