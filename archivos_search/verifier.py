"""Stage-3 high-resolution cropped paleographic verifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from archivos_search.config import DEFAULT_PERSON_A, DEFAULT_PERSON_B, HardwareProfile
from archivos_search.db import ArchiveDB
from archivos_search.matcher import search_pages
from archivos_search.preprocess import build_verification_crops
from archivos_search.vlm_engine import BaseVLMEngine


def build_skeptical_verify_prompt(
    region_name: str,
    person_a: str,
    person_b: str,
    matched_snippet: str = "",
) -> str:
    snippet_note = (
        f"\nFragmento previo detectado en Pass-1 (trátalo con escepticismo, puede contener errores de lectura):\n\"{matched_snippet[:300]}\"\n"
        if matched_snippet
        else ""
    )
    return f"""Eres un paleógrafo forense escéptico examinando un recorte en ultra-alta resolución ({region_name}) de un libro manuscrito del Registro Civil en español.
Tu tarea es una inspección paleográfica objetiva trazo por trazo para evaluar si en este recorte aparecen los nombres objetivo (o variantes muy próximas) sin dejarte llevar por sesgo de confirmación:
- Persona A buscada: "{person_a}"
- Persona B buscada: "{person_b}"
{snippet_note}
Instrucciones estrictas:
1. Lee literalmente letra por letra los nombres propios visibles en este recorte.
2. Si una palabra es ambigua por la caligrafía cursiva, enumera 2 o 3 lecturas paleográficas plausibles.
3. Indica objetivamente si los trazos de tinta podrían leerse como los nombres buscados o si claramente deletrean otros nombres distintos.

Responde con este formato exacto:
LECTURA_ALTA_RESOLUCION: [transcripción fiel de los nombres y cláusulas visibles en este recorte]
LECTURAS_ALTERNATIVAS: [variantes paleográficas plausibles de nombres dudosos, o Ninguna]
VEREDICTO_PALEOGRAFICO: [Compatible | Posible variante cursiva | Claramente otros nombres | Sin nombres relevantes en este recorte] — [justificación breve basada en trazos concretos]"""


def verify_single_page(
    db: ArchiveDB,
    data_dir: Path,
    engine: BaseVLMEngine,
    profile: HardwareProfile,
    page_id: int,
    *,
    person_a: str = DEFAULT_PERSON_A,
    person_b: str = DEFAULT_PERSON_B,
    matched_snippet: str = "",
) -> dict[str, Any]:
    """Run Stage-3 cropped paleographic verification on one page and save to SQLite."""
    page = db.get_page(page_id)
    if page is None:
        raise ValueError(f"Page {page_id} not found in database")

    full_path = data_dir / page["rel_path"]
    crops = build_verification_crops(
        full_path,
        frame_idx=int(page.get("frame_idx", 0)),
        has_vertical_margin=bool(page.get("has_vertical_margin", 0)),
        max_dim=profile.verify_max_dim,
    )

    transcription_parts: list[str] = []
    notes_parts: list[str] = []

    for region_name, crop_img in crops.items():
        prompt = build_skeptical_verify_prompt(
            region_name=region_name,
            person_a=person_a,
            person_b=person_b,
            matched_snippet=matched_snippet,
        )
        out = engine.infer_one(
            crop_img,
            prompt,
            max_new_tokens=512,
            meta={"rel_path": page["rel_path"], "region": region_name},
        )
        notes_parts.append(f"[{region_name}]\n{out.strip()}")
        for line in out.splitlines():
            if line.strip().upper().startswith("LECTURA_ALTA_RESOLUCION:"):
                val = line.split(":", 1)[1].strip()
                if val:
                    transcription_parts.append(f"[{region_name}] {val}")

    highres_transcription = "\n".join(transcription_parts).strip() or "\n\n".join(notes_parts)
    paleographic_notes = "\n\n".join(notes_parts).strip()
    db.save_verification(page_id, highres_transcription, paleographic_notes)
    return {
        "page_id": page_id,
        "rel_path": page["rel_path"],
        "regions_verified": list(crops.keys()),
        "highres_transcription": highres_transcription,
        "paleographic_notes": paleographic_notes,
    }


def verify_top_candidates(
    db: ArchiveDB,
    data_dir: Path,
    engine: BaseVLMEngine,
    profile: HardwareProfile,
    *,
    person_a: str = DEFAULT_PERSON_A,
    person_b: str = DEFAULT_PERSON_B,
    top_k: int = 25,
    sensitivity: str = "remotely_similar",
    progress_callback: Any | None = None,
) -> list[dict[str, Any]]:
    """Run Stage-3 cropped paleographic verification on the top K ranked search candidates."""
    pages = db.get_done_pages_for_search()
    hits = search_pages(pages, person_a, person_b, sensitivity=sensitivity)
    selected_ids: list[tuple[int, str]] = []
    seen: set[int] = set()
    for hit in hits:
        if hit.page_id not in seen:
            seen.add(hit.page_id)
            selected_ids.append((hit.page_id, hit.snippet))
        if hit.second_page_id and hit.second_page_id not in seen and len(selected_ids) < top_k:
            seen.add(hit.second_page_id)
            selected_ids.append((hit.second_page_id, hit.snippet))
        if len(selected_ids) >= top_k:
            break

    results: list[dict[str, Any]] = []
    total = len(selected_ids)
    for idx, (pid, snippet) in enumerate(selected_ids, start=1):
        res = verify_single_page(
            db,
            data_dir,
            engine,
            profile,
            pid,
            person_a=person_a,
            person_b=person_b,
            matched_snippet=snippet,
        )
        results.append(res)
        if progress_callback is not None:
            progress_callback(idx, total, res)
    return results
