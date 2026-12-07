"""Tests for Spanish genealogical, phonetic, paleographic, cross-page, and precision-guard couple matching."""

from __future__ import annotations

import time

from archivos_search.config import DEFAULT_PERSON_A, DEFAULT_PERSON_B
from archivos_search.matcher import (
    dehyphenate_and_normalize,
    search_pages,
    spanish_paleo_key,
    token_similarity,
)


def _page(
    page_id: int,
    text: str,
    *,
    book_id: str = "1702019",
    seq_index: int = 0,
    margin_text: str = "",
    entries: list[str] | None = None,
) -> dict:
    return {
        "id": page_id,
        "book_id": book_id,
        "seq_index": seq_index,
        "frame_idx": 0,
        "page_num": seq_index + 1,
        "rel_path": f"{book_id}/page_{seq_index + 1:04d}.tif",
        "folio_str": str(seq_index + 1),
        "page_type": "acta",
        "margin_text": margin_text,
        "vertical_margin_text": "",
        "normalized_text": dehyphenate_and_normalize(text),
        "raw_vlm_output": text,
        "entries": [{"id": i, "entry_type": "registro", "raw_span": e} for i, e in enumerate(entries or [])],
    }


def test_phonetic_and_cursive_token_similarities():
    # Spanish phonetic equivalences
    assert spanish_paleo_key("Díaz") == spanish_paleo_key("Dias")
    assert spanish_paleo_key("Plaza") == spanish_paleo_key("Plasa")
    assert spanish_paleo_key("Alba") == spanish_paleo_key("Alva")

    # Cursive confusable variants from PLAN.md
    for variant in ("artori", "ostori", "ortoni", "oltori", "orteri", "astori"):
        assert token_similarity(variant, "ortori") >= 0.72, f"ortori vs {variant}"
    for variant in ("fonte", "monte", "ponce"):
        assert token_similarity(variant, "ponte") >= 0.72, f"ponte vs {variant}"
    for variant in ("rosa", "rosita", "rosalina", "romina"):
        assert token_similarity(variant, "rosina") >= 0.70, f"rosina vs {variant}"
    for variant in ("mariano", "marcio", "marcos", "mauro"):
        assert token_similarity(variant, "mario") >= 0.70, f"mario vs {variant}"


def test_dehyphenation_and_abbreviations():
    raw = "Doña Mª Orto-\nri Díaz y Don Mario Plaza"
    norm = dehyphenate_and_normalize(raw)
    assert "ortori" in norm
    assert "maria" in norm
    assert "dona" not in norm
    assert "don " not in norm


def test_exact_couple_match():
    pages = [
        _page(
            1,
            "Acta No 12. Contrayentes: Don Mario Plaza Ponte Delgado, casado con Doña Rosina Alba Ortori Díaz.",
        )
    ]
    hits = search_pages(pages, DEFAULT_PERSON_A, DEFAULT_PERSON_B)
    assert len(hits) == 1
    assert hits[0].tier == 1
    assert hits[0].joint_score >= 0.90
    assert hits[0].has_marital_context is True


def test_dropped_middle_and_second_surnames():
    pages = [
        _page(
            2,
            "Hija legítima de los esposos Mario Ponte, casado, y Rosa Ortori, casada.",
        )
    ]
    hits = search_pages(pages, DEFAULT_PERSON_A, DEFAULT_PERSON_B)
    assert len(hits) == 1
    assert hits[0].tier == 1
    assert hits[0].joint_score >= 0.70


def test_cursive_remotely_similar_variants():
    pages = [
        _page(
            3,
            "Los esposos Mariano Fonte Delgado y Rosalina Artori Dias, casados en esta ciudad.",
        )
    ]
    hits = search_pages(pages, DEFAULT_PERSON_A, DEFAULT_PERSON_B)
    assert len(hits) == 1
    assert hits[0].tier in (1, 2)
    assert hits[0].joint_score >= 0.60


def test_inverted_index_order():
    pages = [
        _page(
            4,
            "ÍNDICE: Plaza Ponte, Mario — Alba Ortori, Rosina ...... folio 118",
            entries=["Plaza Ponte, Mario — Alba Ortori, Rosina"],
        )
    ]
    hits = search_pages(pages, DEFAULT_PERSON_A, DEFAULT_PERSON_B)
    assert len(hits) == 1
    assert hits[0].tier == 1
    assert hits[0].joint_score >= 0.80


def test_married_surname_bridge():
    pages = [
        _page(
            5,
            "Compareció la señora Rosina Ortori de Plaza, casada, domiciliada en Santo Domingo.",
        )
    ]
    hits = search_pages(pages, DEFAULT_PERSON_A, DEFAULT_PERSON_B)
    assert len(hits) == 1
    assert hits[0].tier == 1
    assert hits[0].is_married_surname_bridge is True
    assert hits[0].joint_score >= 0.70


def test_cross_page_folio_split():
    p1 = _page(
        10,
        "Acta No 29. En la ciudad de Santo Domingo compareció el contrayente Don Mario Plaza Ponte Delgado, soltero, mayor de edad, para contraer matrimonio con ",
        seq_index=40,
    )
    p2 = _page(
        11,
        "la señorita Doña Rosina Alba Ortori Díaz, hija legítima de padres conocidos, quedando ambos legalmente casados.",
        seq_index=41,
    )
    hits = search_pages([p1, p2], DEFAULT_PERSON_A, DEFAULT_PERSON_B, include_cross_page=True)
    xp_hits = [h for h in hits if h.is_cross_page]
    assert len(xp_hits) == 1
    assert xp_hits[0].tier == 1
    assert xp_hits[0].page_id == 10 and xp_hits[0].second_page_id == 11
    assert xp_hits[0].joint_score >= 0.85


def test_rare_single_anchor_safety_net():
    pages = [
        _page(
            12,
            "Testigo presente: Pedro Ortori, vecino de esta común.",
        )
    ]
    hits = search_pages(pages, DEFAULT_PERSON_A, DEFAULT_PERSON_B, sensitivity="remotely_similar")
    assert len(hits) == 1
    assert hits[0].tier == 3


def test_negative_precision_guard_common_names():
    pages = [
        _page(
            20,
            "Acta No 8. Contrayentes: Juan Pérez Díaz, casado con María Rosa Delgado, esposos vecinos de Santo Domingo.",
        )
    ]
    hits = search_pages(pages, DEFAULT_PERSON_A, DEFAULT_PERSON_B, sensitivity="remotely_similar")
    # Precision guard MUST keep common-name-only coincidences below 0.40 (and out of Tier 1/2/3!)
    assert hits == [] or max(h.joint_score for h in hits) < 0.40


def test_performance_881_pages_under_50ms():
    filler = "En la ciudad de Santo Domingo comparecieron Juan Perez Garcia y Carmen Rodriguez Lopez para contraer matrimonio civil."
    pages = [_page(i + 1, filler, seq_index=i) for i in range(881)]
    pages[500] = _page(501, "Contrayentes: Mario Plaza Ponte Delgado y Rosina Alba Ortori Diaz.", seq_index=500)
    # Warm lru_cache slightly as in a live server/CLI session, then measure
    _ = search_pages(pages[:5], DEFAULT_PERSON_A, DEFAULT_PERSON_B)
    t0 = time.perf_counter()
    hits = search_pages(pages, DEFAULT_PERSON_A, DEFAULT_PERSON_B)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert any(h.page_id == 501 and h.tier == 1 for h in hits)
    assert elapsed_ms < 50.0
