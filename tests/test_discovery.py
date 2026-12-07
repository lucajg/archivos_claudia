"""Tests for recursive archive discovery, canonical book unification, natural sorting, and relative DB paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from archivos_search.db import ArchiveDB
from archivos_search.discovery import (
    derive_canonical_book_id,
    discover_archive,
    parse_page_counter,
    strip_gdrive_suffix,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def test_strip_gdrive_suffix_and_book_id():
    assert strip_gdrive_suffix("1702019-20261206T234807Z-1-001") == "1702019"
    assert strip_gdrive_suffix("1702019-20261206T234807Z-1-003") == "1702019"
    assert strip_gdrive_suffix("LIBRO_E335-20261206T234544Z-1-001") == "LIBRO_E335"

    b1 = derive_canonical_book_id(
        "1702019-20261206T234807Z-1-001/1702019/DREP0152D_00009.tif", "DREP0152D"
    )
    b2 = derive_canonical_book_id(
        "1702019-20261206T234807Z-1-002/1702019/DREP0152D_00541.tif", "DREP0152D"
    )
    b3 = derive_canonical_book_id(
        "1702019-20261206T234807Z-1-003/1702019/DREP0152D_00001.tif", "DREP0152D"
    )
    assert b1 == b2 == b3 == "1702019"


def test_parse_page_counter_variants():
    _, num, sub = parse_page_counter("DREP0152D_00015-DR-Santo-Domingo-Matrimonios-E-30-DE-2019_00001-aa.tif")
    assert (num, sub) == (1, "aa")
    _, num2, sub2 = parse_page_counter("DREP0152D_00015-DR-Santo-Domingo-Matrimonios-E-30-DE-2019_00545.tif")
    assert (num2, sub2) == (545, "")
    _, num3, sub3 = parse_page_counter("oficialia_civil_0041.jpg")
    assert (num3, sub3) == (41, "")


@pytest.mark.skipif(not DATA_DIR.exists(), reason="Real ./data archive not present")
def test_real_archive_discovery_and_canonical_ordering(tmp_path: Path):
    pages = discover_archive(DATA_DIR)

    # Confirm exact 881 valid scan paths (547 .tif + 334 .jpg) and Thumbs.db / EvalAudit.log ignored
    assert len(pages) == 881
    tifs = [p for p in pages if p.rel_path.lower().endswith(".tif")]
    jpgs = [p for p in pages if p.rel_path.lower().endswith(".jpg")]
    assert len(tifs) == 547
    assert len(jpgs) == 334

    for p in pages:
        assert not p.rel_path.startswith("/")
        assert "thumbs.db" not in p.rel_path.lower()
        assert "evalaudit.log" not in p.rel_path.lower()
        assert "\\" not in p.rel_path

    # All 547 TIFFs across -001, -002, -003 unified into one contiguous sorted book (1702019)
    book_1702 = [p for p in pages if p.book_id == "1702019"]
    book_e335 = [p for p in pages if p.book_id == "LIBRO_E335"]
    assert len(book_1702) == 547
    assert len(book_e335) == 334

    # Verify natural sort: 00001-aa, 00001-ab, 00001, ..., 00545
    assert [p.seq_index for p in book_1702] == list(range(547))
    assert book_1702[0].rel_path.endswith("_00001-aa.tif")
    assert book_1702[1].rel_path.endswith("_00001-ab.tif")
    assert book_1702[2].rel_path.endswith("_00001.tif")
    assert book_1702[-1].rel_path.endswith("_00545.tif")
    assert [p.page_num for p in book_1702] == sorted(p.page_num for p in book_1702)

    # Back-of-book alphabetical indexes prioritized (priority == 10)
    idx_335 = [p for p in book_e335 if p.rel_path.endswith("oficialia_civil_0335.jpg")][0]
    idx_544 = [p for p in book_1702 if p.rel_path.endswith("_00544.tif")][0]
    mid_41 = [p for p in book_e335 if p.rel_path.endswith("oficialia_civil_0041.jpg")][0]
    assert idx_335.scan_priority == 10
    assert idx_544.scan_priority == 10
    assert mid_41.scan_priority == 50

    # Verify portable relative storage inside SQLite
    db = ArchiveDB(tmp_path / "test_discovery.db")
    res = db.upsert_discovered_pages(pages)
    assert res["inserted"] == 881
    pending = db.get_pending_pages(limit=20)
    assert all(row["scan_priority"] == 10 for row in pending)
    assert all(not Path(row["rel_path"]).is_absolute() for row in pending)
