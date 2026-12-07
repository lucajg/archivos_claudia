"""FastAPI web inspector backend with in-memory TIFF/JPG->JPEG streaming and background scan worker."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from archivos_search.cli import run_scan_pipeline, sync_discovery
from archivos_search.config import (
    DEFAULT_PERSON_A,
    DEFAULT_PERSON_B,
    detect_gpu_info,
    get_profile,
    resolve_data_dir,
    resolve_db_path,
)
from archivos_search.db import ArchiveDB
from archivos_search.matcher import search_pages
from archivos_search.preprocess import render_page_jpeg_bytes
from archivos_search.verifier import verify_single_page, verify_top_candidates
from archivos_search.vlm_engine import create_vlm_engine

STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


class ReviewPayload(BaseModel):
    verdict: str | None = None
    note: str = ""


class ScanStartPayload(BaseModel):
    profile: str | None = None
    backend: str | None = None
    model: str | None = None
    api_base: str | None = None
    batch_size: int | None = None
    limit: int | None = None
    book_id: str | None = None
    person_a: str = DEFAULT_PERSON_A
    person_b: str = DEFAULT_PERSON_B


class VerifyPayload(BaseModel):
    top_k: int = 25
    page_id: int | None = None
    person_a: str = DEFAULT_PERSON_A
    person_b: str = DEFAULT_PERSON_B
    profile: str | None = None
    backend: str | None = None
    model: str | None = None
    api_base: str | None = None


class BackgroundWorkerState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.scan_thread: threading.Thread | None = None
        self.verify_thread: threading.Thread | None = None
        self.running = False
        self.verifying = False
        self.current_page: str | None = None
        self.processed_this_run = 0
        self.total_this_run = 0
        self.pages_per_min = 0.0
        self.eta_seconds = 0.0
        self.verify_progress = ""
        self.last_error: str | None = None
        self.recent_alerts: list[dict[str, Any]] = []

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "running": self.running,
                "verifying": self.verifying,
                "current_page": self.current_page,
                "processed_this_run": self.processed_this_run,
                "total_this_run": self.total_this_run,
                "pages_per_min": self.pages_per_min,
                "eta_seconds": self.eta_seconds,
                "verify_progress": self.verify_progress,
                "last_error": self.last_error,
                "recent_alerts": list(self.recent_alerts[-20:]),
            }


def create_app(
    *,
    data_dir: str | Path | None = None,
    db_path: str | Path | None = None,
    default_profile: str | None = None,
    default_backend: str | None = None,
    default_api_base: str | None = None,
    default_model: str | None = None,
) -> FastAPI:
    resolved_data_dir = resolve_data_dir(data_dir)
    resolved_db_path = resolve_db_path(db_path)
    db = ArchiveDB(resolved_db_path)
    if resolved_data_dir.exists():
        sync_discovery(db, resolved_data_dir)

    active_profile = get_profile(default_profile)
    worker = BackgroundWorkerState()
    gpu_info = detect_gpu_info()

    app = FastAPI(title="archivos_claudia Archival Inspector", version="0.1.0")
    app.state.db = db
    app.state.data_dir = resolved_data_dir
    app.state.worker = worker

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        if not STATIC_INDEX_PATH.exists():
            raise HTTPException(status_code=500, detail="Inspector index.html not found")
        return HTMLResponse(content=STATIC_INDEX_PATH.read_text(encoding="utf-8"))

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        summary = db.get_status_summary()
        return {
            "data_dir_exists": resolved_data_dir.exists(),
            "profile": {
                "name": active_profile.name,
                "backend": default_backend or active_profile.backend,
                "model_id": default_model or active_profile.model_id,
                "description": active_profile.description,
            },
            "gpu": gpu_info,
            "defaults": {
                "person_a": DEFAULT_PERSON_A,
                "person_b": DEFAULT_PERSON_B,
            },
            "summary": summary,
            "worker": worker.snapshot(),
        }

    @app.post("/api/discover")
    def api_discover() -> dict[str, Any]:
        if not resolved_data_dir.exists():
            raise HTTPException(status_code=404, detail="Configured data_dir does not exist")
        return sync_discovery(db, resolved_data_dir)

    @app.get("/api/search")
    def api_search(
        person_a: str = Query(DEFAULT_PERSON_A),
        person_b: str = Query(DEFAULT_PERSON_B),
        sensitivity: str = Query("remotely_similar"),
        tab: str = Query("all"),
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        tab_key = tab.strip().lower()

        if tab_key == "corrupt_skipped":
            pages = db.list_pages(status=("corrupt", "skipped_spine", "error"), limit=1000)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            items = [
                {
                    "tier": 0,
                    "tier_label": p["status"],
                    "joint_score": 0.0,
                    "score_a": 0.0,
                    "score_b": 0.0,
                    "page_id": p["id"],
                    "book_id": p["book_id"],
                    "seq_index": p["seq_index"],
                    "page_num": p.get("page_num"),
                    "rel_path": p["rel_path"],
                    "folio_str": p.get("folio_str") or "",
                    "page_type": p.get("page_type") or p["status"],
                    "is_cross_page": False,
                    "second_page_id": None,
                    "matched_span_a": "",
                    "matched_span_b": "",
                    "snippet": p.get("error_msg") or p["status"],
                    "review_verdict": p.get("review_verdict"),
                    "verified": bool(p.get("verified_at")),
                    "status": p["status"],
                }
                for p in pages
            ]
            return {"elapsed_ms": round(elapsed_ms, 2), "total_done": len(pages), "hits": items}

        if tab_key == "reviewed":
            pages = db.list_pages(reviewed_only=True, limit=1000)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            items = [
                {
                    "tier": 0,
                    "tier_label": f"Reviewed ({p.get('review_verdict')})",
                    "joint_score": 1.0 if p.get("review_verdict") == "match" else 0.5,
                    "score_a": 0.0,
                    "score_b": 0.0,
                    "page_id": p["id"],
                    "book_id": p["book_id"],
                    "seq_index": p["seq_index"],
                    "page_num": p.get("page_num"),
                    "rel_path": p["rel_path"],
                    "folio_str": p.get("folio_str") or "",
                    "page_type": p.get("page_type") or "",
                    "is_cross_page": False,
                    "second_page_id": None,
                    "matched_span_a": "",
                    "matched_span_b": "",
                    "snippet": (p.get("review_note") or p.get("margin_text") or p.get("normalized_text") or "")[:300],
                    "review_verdict": p.get("review_verdict"),
                    "verified": bool(p.get("verified_at")),
                    "status": p["status"],
                }
                for p in pages
            ]
            return {"elapsed_ms": round(elapsed_ms, 2), "total_done": len(pages), "hits": items}

        done_pages = db.get_done_pages_for_search()
        hits = search_pages(done_pages, person_a, person_b, sensitivity=sensitivity)
        if tab_key == "couple":
            hits = [h for h in hits if h.tier in (1, 2)]
        elif tab_key == "cross_page":
            hits = [h for h in hits if h.is_cross_page]
        elif tab_key == "single_anchor":
            hits = [h for h in hits if h.tier == 3]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "elapsed_ms": round(elapsed_ms, 2),
            "total_done": len(done_pages),
            "hits": [h.to_dict() for h in hits],
        }

    @app.get("/api/pages")
    def api_list_pages(book_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        return db.list_pages(book_id=book_id, limit=min(limit, 2000))

    @app.get("/api/pages/{page_id}")
    def api_get_page(page_id: int) -> dict[str, Any]:
        page = db.get_page(page_id)
        if page is None:
            raise HTTPException(status_code=404, detail="Page not found")
        return page

    @app.get("/api/pages/{page_id}/image")
    def api_get_page_image(
        page_id: int,
        enhance: int = Query(0, ge=0, le=1),
        rotate: int = Query(0),
        max_dim: int = Query(2800, ge=256, le=5000),
    ) -> Response:
        page = db.get_page(page_id)
        if page is None:
            raise HTTPException(status_code=404, detail="Page not found")
        full_path = resolved_data_dir / page["rel_path"]
        if not full_path.exists():
            raise HTTPException(status_code=404, detail="Source scan file not found on disk")
        try:
            jpeg_bytes = render_page_jpeg_bytes(
                full_path,
                frame_idx=int(page.get("frame_idx", 0)),
                enhance=bool(enhance),
                rotate=rotate,
                max_dim=max_dim,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Unable to decode scan: {exc}") from exc

        return Response(
            content=jpeg_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "private, max-age=300"},
        )

    @app.post("/api/pages/{page_id}/review")
    def api_set_review(page_id: int, payload: ReviewPayload) -> dict[str, Any]:
        page = db.get_page(page_id)
        if page is None:
            raise HTTPException(status_code=404, detail="Page not found")
        if not payload.verdict:
            db.clear_review(page_id)
            return {"page_id": page_id, "verdict": None, "note": ""}
        try:
            return db.set_review(page_id, payload.verdict, payload.note)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/scan/start")
    def api_scan_start(payload: ScanStartPayload) -> dict[str, Any]:
        with worker.lock:
            if worker.running:
                return {"status": "already_running", "worker": worker.snapshot()}
            worker.running = True
            worker.stop_event.clear()
            worker.last_error = None
            worker.processed_this_run = 0
            worker.total_this_run = 0

        prof = get_profile(payload.profile or default_profile)
        backend_name = payload.backend or default_backend or prof.backend
        model_id = payload.model or default_model
        api_base = payload.api_base or default_api_base

        def _bg_scan() -> None:
            engine = None
            try:
                engine = create_vlm_engine(
                    prof,
                    backend=backend_name,
                    model_id=model_id,
                    api_base=api_base,
                )

                def _on_progress(info: dict[str, Any]) -> None:
                    with worker.lock:
                        worker.processed_this_run = info["processed"]
                        worker.total_this_run = info["total"]
                        worker.current_page = info["current_rel_path"]
                        worker.pages_per_min = info["pages_per_min"]
                        worker.eta_seconds = info["eta_seconds"]

                def _on_alert(hit: Any) -> None:
                    with worker.lock:
                        worker.recent_alerts.append(hit.to_dict())

                run_scan_pipeline(
                    db,
                    resolved_data_dir,
                    engine,
                    prof,
                    batch_size=payload.batch_size,
                    limit=payload.limit,
                    book_id=payload.book_id,
                    person_a=payload.person_a,
                    person_b=payload.person_b,
                    stop_event=worker.stop_event,
                    on_progress=_on_progress,
                    on_alert=_on_alert,
                    quiet=True,
                )
            except Exception as exc:
                with worker.lock:
                    worker.last_error = f"{type(exc).__name__}: {exc}"
            finally:
                if engine is not None:
                    engine.close()
                with worker.lock:
                    worker.running = False
                    worker.current_page = None

        t = threading.Thread(target=_bg_scan, daemon=True, name="archivos-scan-worker")
        worker.scan_thread = t
        t.start()
        return {"status": "started", "worker": worker.snapshot()}

    @app.post("/api/scan/pause")
    def api_scan_pause() -> dict[str, Any]:
        worker.stop_event.set()
        return {"status": "pausing", "worker": worker.snapshot()}

    @app.post("/api/verify")
    def api_verify(payload: VerifyPayload) -> dict[str, Any]:
        with worker.lock:
            if worker.verifying or worker.running:
                return {"status": "busy", "worker": worker.snapshot()}
            worker.verifying = True
            worker.verify_progress = "Starting Stage-3 verification..."
            worker.last_error = None

        prof = get_profile(payload.profile or default_profile)
        backend_name = payload.backend or default_backend or prof.backend
        model_id = payload.model or default_model
        api_base = payload.api_base or default_api_base

        def _bg_verify() -> None:
            engine = None
            try:
                engine = create_vlm_engine(
                    prof,
                    backend=backend_name,
                    model_id=model_id,
                    api_base=api_base,
                )
                if payload.page_id is not None:
                    verify_single_page(
                        db,
                        resolved_data_dir,
                        engine,
                        prof,
                        payload.page_id,
                        person_a=payload.person_a,
                        person_b=payload.person_b,
                    )
                    with worker.lock:
                        worker.verify_progress = f"Verified page {payload.page_id}"
                else:
                    def _cb(i: int, total: int, res: dict[str, Any]) -> None:
                        with worker.lock:
                            worker.verify_progress = f"Verified {i}/{total}: {res['rel_path']}"

                    verify_top_candidates(
                        db,
                        resolved_data_dir,
                        engine,
                        prof,
                        person_a=payload.person_a,
                        person_b=payload.person_b,
                        top_k=payload.top_k,
                        progress_callback=_cb,
                    )
                    with worker.lock:
                        worker.verify_progress = "Stage-3 verification complete"
            except Exception as exc:
                with worker.lock:
                    worker.last_error = f"{type(exc).__name__}: {exc}"
            finally:
                if engine is not None:
                    engine.close()
                with worker.lock:
                    worker.verifying = False

        t = threading.Thread(target=_bg_verify, daemon=True, name="archivos-verify-worker")
        worker.verify_thread = t
        t.start()
        return {"status": "started", "worker": worker.snapshot()}

    return app
