"""End-to-end MockVLM pipeline tests and FastAPI TIFF/JPG in-memory streaming tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from archivos_search.cli import run_scan_pipeline
from archivos_search.config import DEFAULT_PERSON_A, DEFAULT_PERSON_B, get_profile
from archivos_search.db import ArchiveDB
from archivos_search.server import create_app
from archivos_search.verifier import verify_top_candidates
from archivos_search.vlm_engine import (
    VERTICAL_MARGIN_BLIND_PROMPT,
    MockVLMBackend,
    parse_vlm_extraction,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def test_parse_extraction_no_margin_duplication_and_mock_vertical_detection():
    from PIL import Image

    raw = (
        "TIPO: acta\n"
        "FOLIO: ** 9\n"
        "FECHAS: 1941\n"
        "MARGEN: Sumilla Unica XYZ\n"
        "REGISTROS:\n"
        "- Registro Uno\n"
        "TRANSCRIPCION:\n"
        "Cuerpo del acta."
    )
    parsed = parse_vlm_extraction(raw)
    assert parsed.folio_str == "9"
    norm = parsed.build_normalized_text()
    assert norm.count("sumilla unica xyz") == 1

    # MockVLMBackend detects vertical margin via region meta OR prompt wording
    mock = MockVLMBackend()
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    out_meta = mock.infer_one(
        img,
        "dummy prompt",
        meta={"rel_path": "1702019/x_00009.tif", "region": "vertical_margin"},
    )
    assert "1959" in out_meta
    out_prompt = mock.infer_one(
        img,
        VERTICAL_MARGIN_BLIND_PROMPT,
        meta={"rel_path": "1702019/x_00009.tif"},
    )
    assert "1959" in out_prompt


@pytest.mark.skipif(not DATA_DIR.exists(), reason="Real ./data archive not present")
def test_end_to_end_mock_pipeline_and_fastapi_streaming(tmp_path: Path):
    db_path = tmp_path / "pipeline_test.db"
    db = ArchiveDB(db_path)
    profile = get_profile("5090")

    mock_engine = MockVLMBackend(
        responses_by_substr={
            "oficialia_civil_0041.jpg": (
                "TIPO: acta\n"
                "FOLIO: 41\n"
                "FECHAS: 1926\n"
                "MARGEN: Nº 28 Hans Peder Hollesen y Rigmor Andersen\n"
                "REGISTROS:\n"
                "- Contrayentes: Hans Peder Hollesen casado con Rigmor Andersen\n"
                "- Padres de la esposa: esposos Otto Andersen y Suzana Johanresen\n"
                "TRANSCRIPCION:\n"
                "Comparecieron Hans Peder Hollesen y Rigmor Andersen, hija de Otto Andersen y Suzana Johanresen."
            ),
            "_00009.tif": (
                "TIPO: acta\n"
                "FOLIO: 9\n"
                "FECHAS: 1941\n"
                "MARGEN: Manuel Perdomo Vizcaíno y Isabel Castro Corporán\n"
                "REGISTROS:\n"
                "- Esposos Rosina Alba Ortori Diaz y Mario Plaza Ponte Delgado (testigo)\n"
                "TRANSCRIPCION:\n"
                "Acta de matrimonio de Manuel Perdomo Vizcaíno con Isabel Castro Corporán. "
                "Mención de los esposos Rosina Alba Ortori Diaz y Mario Plaza Ponte Delgado."
            ),
        }
    )

    stats = run_scan_pipeline(
        db,
        DATA_DIR,
        mock_engine,
        profile,
        file_filters=["oficialia_civil_0041.jpg", "_00009.tif", "oficialia_civil_0003.jpg", "_00545.tif"],
        quiet=True,
    )
    assert stats["done"] == 2
    assert stats["corrupt"] == 1
    assert stats["skipped_spine"] == 1
    assert len(stats["alerts"]) >= 1

    # Verify Stage-3 verifier runs on top candidates cleanly
    v_results = verify_top_candidates(
        db,
        DATA_DIR,
        mock_engine,
        profile,
        person_a=DEFAULT_PERSON_A,
        person_b=DEFAULT_PERSON_B,
        top_k=5,
    )
    assert len(v_results) >= 1
    assert "vertical_left_margin_cw90" in v_results[0]["regions_verified"]

    # Track files before calling FastAPI image streaming to assert ZERO files written to disk
    tmp_files_before = set(tmp_path.rglob("*"))

    app = create_app(data_dir=DATA_DIR, db_path=db_path, default_profile="5090", default_backend="mock")
    client = TestClient(app)

    # 1. HTML Inspector UI loads cleanly (offline-ready, zero CDN)
    resp_ui = client.get("/")
    assert resp_ui.status_code == 200
    assert "archivos_claudia" in resp_ui.text
    assert "https://" not in resp_ui.text and "http://" not in resp_ui.text

    # 2. /api/status
    resp_status = client.get("/api/status")
    assert resp_status.status_code == 200
    st = resp_status.json()
    assert st["summary"]["counts"]["done"] == 2
    assert st["summary"]["counts"]["corrupt"] == 1
    assert st["summary"]["counts"]["skipped_spine"] == 1

    # 3. /api/search
    resp_search = client.get(
        "/api/search",
        params={"person_a": DEFAULT_PERSON_A, "person_b": DEFAULT_PERSON_B, "sensitivity": "remotely_similar"},
    )
    assert resp_search.status_code == 200
    hits = resp_search.json()["hits"]
    assert len(hits) >= 1
    tif_page_id = hits[0]["page_id"]
    assert hits[0]["tier"] == 1
    assert hits[0]["verified"] is True

    # Find JPG page ID
    resp_jpg_search = client.get(
        "/api/search",
        params={"person_a": "Hans Peder Hollesen", "person_b": "Rigmor Andersen"},
    )
    assert resp_jpg_search.status_code == 200
    jpg_hits = resp_jpg_search.json()["hits"]
    assert len(jpg_hits) == 1
    jpg_page_id = jpg_hits[0]["page_id"]

    # 4. /api/pages/{id}/review persistence
    resp_rev = client.post(
        f"/api/pages/{tif_page_id}/review",
        json={"verdict": "match", "note": "Confirmed test couple"},
    )
    assert resp_rev.status_code == 200
    assert resp_rev.json()["verdict"] == "match"

    resp_detail = client.get(f"/api/pages/{tif_page_id}")
    assert resp_detail.status_code == 200
    detail = resp_detail.json()
    assert detail["review_verdict"] == "match"
    assert detail["review_note"] == "Confirmed test couple"
    assert detail["vertical_margin_text"]

    # 5. /api/pages/{id}/image streams valid JPEG bytes (\xff\xd8\xff) for BOTH real .tif and real .jpg
    for pid, enhance, rotate in ((tif_page_id, 0, 0), (tif_page_id, 1, 90), (jpg_page_id, 1, 0)):
        img_resp = client.get(
            f"/api/pages/{pid}/image",
            params={"enhance": enhance, "rotate": rotate, "max_dim": 1200},
        )
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"] == "image/jpeg"
        assert img_resp.content[:3] == b"\xff\xd8\xff"
        assert len(img_resp.content) > 5000

    # Assert zero image files were written to disk in tmp_path
    tmp_files_after = set(tmp_path.rglob("*"))
    new_files = [p for p in (tmp_files_after - tmp_files_before) if not p.name.startswith("pipeline_test.db")]
    assert new_files == []
