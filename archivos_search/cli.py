"""Command-line interface and resumable archival scanning pipeline for archivos-search."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

from archivos_search.config import (
    DEFAULT_PERSON_A,
    DEFAULT_PERSON_B,
    HardwareProfile,
    detect_gpu_info,
    get_profile,
    resolve_data_dir,
    resolve_db_path,
)
from archivos_search.db import ArchiveDB
from archivos_search.discovery import discover_archive
from archivos_search.matcher import SearchHit, search_pages
from archivos_search.preprocess import (
    crop_vertical_left_margin,
    preprocess_page_for_vlm,
    resize_to_pixel_budget,
)
from archivos_search.verifier import verify_single_page, verify_top_candidates
from archivos_search.vlm_engine import (
    PASS1_BLIND_PROMPT,
    VERTICAL_MARGIN_BLIND_PROMPT,
    BaseVLMEngine,
    create_vlm_engine,
    parse_vlm_extraction,
)


def sync_discovery(db: ArchiveDB, data_dir: Path) -> dict[str, int]:
    discovered = discover_archive(data_dir)
    stats = db.upsert_discovered_pages(discovered)
    stats["discovered"] = len(discovered)
    return stats


def run_scan_pipeline(
    db: ArchiveDB,
    data_dir: Path,
    engine: BaseVLMEngine,
    profile: HardwareProfile,
    *,
    batch_size: int | None = None,
    limit: int | None = None,
    book_id: str | None = None,
    include_errors: bool = False,
    file_filters: Sequence[str] | None = None,
    person_a: str = DEFAULT_PERSON_A,
    person_b: str = DEFAULT_PERSON_B,
    stop_event: threading.Event | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    on_alert: Callable[[SearchHit], None] | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Resumable Pass-1 blind indexing pipeline with priority queue and live match alerts."""
    sync_discovery(db, data_dir)

    only_rel_paths: list[str] | None = None
    if file_filters:
        all_pending = db.get_pending_pages(book_id=book_id, include_errors=include_errors)
        matched_paths = [
            p["rel_path"]
            for p in all_pending
            if any(flt in p["rel_path"] for flt in file_filters)
        ]
        only_rel_paths = matched_paths
        if not only_rel_paths:
            return {"processed": 0, "done": 0, "corrupt": 0, "skipped_spine": 0, "errors": 0, "alerts": []}

    pending = db.get_pending_pages(
        limit=limit,
        book_id=book_id,
        include_errors=include_errors,
        only_rel_paths=only_rel_paths,
    )
    total_to_process = len(pending)
    eff_batch = max(1, int(batch_size or profile.batch_size))

    stats: dict[str, Any] = {
        "queued": total_to_process,
        "processed": 0,
        "done": 0,
        "corrupt": 0,
        "skipped_spine": 0,
        "errors": 0,
        "alerts": [],
    }
    if total_to_process == 0:
        return stats

    start_time = time.perf_counter()
    idx = 0

    while idx < total_to_process:
        if stop_event is not None and stop_event.is_set():
            break

        batch_rows = pending[idx : idx + eff_batch]
        idx += len(batch_rows)

        ready_items: list[tuple[dict[str, Any], Any, float]] = []
        for row in batch_rows:
            t0 = time.perf_counter()
            full_path = data_dir / row["rel_path"]
            prep = preprocess_page_for_vlm(
                full_path,
                frame_idx=int(row.get("frame_idx", 0)),
                max_pixels=profile.max_pixels,
                keep_full_res=True,
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            if prep.status == "corrupt":
                db.mark_page_status(
                    row["id"],
                    "corrupt",
                    error_msg=prep.error_msg,
                    processing_ms=elapsed_ms,
                )
                stats["processed"] += 1
                stats["corrupt"] += 1
                if not quiet:
                    print(f"[corrupt] {row['rel_path']} ({prep.error_msg})")
                continue
            if prep.status == "skipped_spine":
                db.mark_page_status(
                    row["id"],
                    "skipped_spine",
                    error_msg=prep.error_msg,
                    width=prep.width,
                    height=prep.height,
                    processing_ms=elapsed_ms,
                )
                stats["processed"] += 1
                stats["skipped_spine"] += 1
                if not quiet:
                    print(f"[skipped_spine] {row['rel_path']} ({prep.width}x{prep.height})")
                continue
            ready_items.append((row, prep, t0))

        if not ready_items:
            continue

        images = [prep.image for _, prep, _ in ready_items]
        prompts = [PASS1_BLIND_PROMPT] * len(ready_items)
        metas = [{"rel_path": row["rel_path"], "page_id": row["id"]} for row, _, _ in ready_items]

        try:
            t_vlm = time.perf_counter()
            raw_outputs = engine.infer_batch(
                images,
                prompts,
                max_new_tokens=profile.max_new_tokens,
                meta=metas,
            )
            vlm_batch_ms = (time.perf_counter() - t_vlm) * 1000.0
            per_page_vlm_ms = vlm_batch_ms / max(1, len(ready_items))
        except Exception as exc:
            for row, prep, _ in ready_items:
                db.mark_page_status(
                    row["id"],
                    "error",
                    error_msg=f"{type(exc).__name__}: {exc}",
                    width=prep.width,
                    height=prep.height,
                    has_vertical_margin=prep.has_vertical_margin,
                )
                stats["processed"] += 1
                stats["errors"] += 1
            if not quiet:
                print(f"[error] Batch failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue

        for (row, prep, t0), raw_out in zip(ready_items, raw_outputs):
            vmargin_text = ""
            if prep.has_vertical_margin == 1 and prep.raw_trimmed_rgb is not None:
                try:
                    v_crop = crop_vertical_left_margin(prep.raw_trimmed_rgb, enhance=True)
                    v_crop = resize_to_pixel_budget(
                        v_crop, max_pixels=min(profile.max_pixels, 1008 * 1344)
                    )
                    v_out = engine.infer_one(
                        v_crop,
                        VERTICAL_MARGIN_BLIND_PROMPT,
                        max_new_tokens=profile.vertical_margin_max_new_tokens,
                        meta={"rel_path": row["rel_path"], "region": "vertical_margin"},
                    )
                    if "SIN_TEXTO" not in v_out.upper():
                        vmargin_text = v_out.strip()
                except Exception:
                    vmargin_text = ""

            parsed = parse_vlm_extraction(raw_out)
            norm_text = parsed.build_normalized_text(vertical_margin_text=vmargin_text)
            total_ms = max(int(per_page_vlm_ms), int((time.perf_counter() - t0) * 1000))

            db.save_page_extraction(
                row["id"],
                width=prep.width,
                height=prep.height,
                has_vertical_margin=prep.has_vertical_margin,
                page_type=parsed.page_type,
                folio_str=parsed.folio_str,
                dates_str=parsed.dates_str,
                margin_text=parsed.margin_text,
                vertical_margin_text=vmargin_text,
                raw_vlm_output=raw_out,
                normalized_text=norm_text,
                model_name=engine.model_name,
                processing_ms=total_ms,
                entries=parsed.entries,
            )
            stats["processed"] += 1
            stats["done"] += 1

            # Check live Tier 1/2/3 alert on this page + its immediate neighbors (cross-page!)
            saved_page = db.get_page(row["id"])
            if saved_page is not None:
                check_pages = [saved_page]
                for neigh_key in ("prev_page_id", "next_page_id"):
                    nid = saved_page.get(neigh_key)
                    if nid:
                        np_row = db.get_page(nid)
                        if np_row and np_row.get("status") == "done":
                            check_pages.append(np_row)
                page_hits = search_pages(check_pages, person_a, person_b, sensitivity="remotely_similar")
                for hit in page_hits:
                    if hit.page_id == saved_page["id"] or hit.second_page_id == saved_page["id"]:
                        stats["alerts"].append(hit.to_dict())
                        if on_alert is not None:
                            on_alert(hit)
                        if not quiet:
                            xp = f" + {hit.second_rel_path}" if hit.is_cross_page else ""
                            print(
                                f"  *** ALERT [Tier {hit.tier} - {hit.tier_label}] "
                                f"score={hit.joint_score:.2f} (A={hit.score_a:.2f}, B={hit.score_b:.2f}) "
                                f"{hit.book_id} {hit.rel_path}{xp} | A='{hit.matched_span_a}' B='{hit.matched_span_b}'"
                            )

            elapsed_total = time.perf_counter() - start_time
            rate = stats["processed"] / max(elapsed_total, 1e-6)
            remaining = max(0, total_to_process - stats["processed"])
            eta_s = remaining / rate if rate > 0 else 0.0

            progress_info = {
                "processed": stats["processed"],
                "total": total_to_process,
                "current_rel_path": row["rel_path"],
                "book_id": row["book_id"],
                "page_type": parsed.page_type,
                "processing_ms": total_ms,
                "pages_per_min": round(rate * 60.0, 2),
                "eta_seconds": round(eta_s, 1),
            }
            if on_progress is not None:
                on_progress(progress_info)
            if not quiet:
                print(
                    f"[{stats['processed']}/{total_to_process}] {row['book_id']} | "
                    f"{Path(row['rel_path']).name} ({parsed.page_type}, {total_ms}ms) "
                    f"rate={rate * 60.0:.1f} pg/min ETA={eta_s:.0f}s"
                )

    return stats


def export_search_report(
    hits: Sequence[SearchHit],
    export_path: Path,
    *,
    person_a: str,
    person_b: str,
    elapsed_ms: float,
) -> None:
    export_path.parent.mkdir(parents=True, exist_ok=True)
    if export_path.suffix.lower() == ".json":
        payload = {
            "person_a": person_a,
            "person_b": person_b,
            "elapsed_ms": round(elapsed_ms, 2),
            "total_hits": len(hits),
            "hits": [h.to_dict() for h in hits],
        }
        export_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return

    lines = [
        f"# Archival Genealogical Search Report",
        "",
        f"- **Person A**: `{person_a}`",
        f"- **Person B**: `{person_b}`",
        f"- **Hits Found**: {len(hits)} (query time: {elapsed_ms:.1f} ms)",
        "",
    ]
    if not hits:
        lines.append("_No matching candidates found._")
    else:
        for tier_num, heading in (
            (1, "Tier 1 — Probable Couple Matches"),
            (2, "Tier 2 — Remotely Similar Couple Candidates"),
            (3, "Tier 3 — Rare Single-Anchor Safety Net"),
        ):
            tier_hits = [h for h in hits if h.tier == tier_num]
            if not tier_hits:
                continue
            lines.append(f"## {heading} ({len(tier_hits)})")
            lines.append("")
            for h in tier_hits:
                xp = f" + `{h.second_rel_path}`" if h.is_cross_page else ""
                flags = []
                if h.is_cross_page:
                    flags.append("cross-page")
                if h.has_marital_context:
                    flags.append("marital-context")
                if h.is_married_surname_bridge:
                    flags.append("married-surname-bridge")
                if h.review_verdict:
                    flags.append(f"review:{h.review_verdict}")
                flag_str = f" _({', '.join(flags)})_" if flags else ""
                lines.append(
                    f"### [{h.book_id}] `{h.rel_path}`{xp} — Score `{h.joint_score:.3f}` "
                    f"(A=`{h.score_a:.2f}`, B=`{h.score_b:.2f}`){flag_str}"
                )
                lines.append(
                    f"- **Folio**: {h.folio_str or 'N/A'} | **Type**: {h.page_type or 'N/A'} | "
                    f"**Matched A**: `{h.matched_span_a or '-'}` | **Matched B**: `{h.matched_span_b or '-'}`"
                )
                snippet_clean = h.snippet.replace("\n", " ")[:350]
                lines.append(f"- **Excerpt**: {snippet_clean}")
                lines.append("")
    export_path.write_text("\n".join(lines), encoding="utf-8")


def _cmd_status(args: argparse.Namespace) -> int:
    data_dir = resolve_data_dir(args.data_dir)
    db_path = resolve_db_path(args.db)
    profile = get_profile(args.profile)
    gpu = detect_gpu_info()
    db = ArchiveDB(db_path)
    if data_dir.exists():
        sync_discovery(db, data_dir)
    summary = db.get_status_summary()

    print(f"Data directory : {data_dir}")
    print(f"Database       : {db_path}")
    print(f"Active profile : {profile.name} ({profile.model_id}, backend={profile.backend})")
    if gpu["cuda_available"]:
        print(
            f"Detected GPU   : {gpu['device_name']} ({gpu['vram_gb']} GiB, "
            f"{gpu['compute_capability']}, recommended={gpu['recommended_profile']})"
        )
    else:
        print("Detected GPU   : None (CPU only)")

    c = summary["counts"]
    print(
        f"\nTotals: {c['total']} pages | done={c['done']} | pending={c['pending']} | "
        f"corrupt={c['corrupt']} | skipped_spine={c['skipped_spine']} | error={c['error']} | "
        f"verified={summary['verified_count']}"
    )
    if summary["books"]:
        print("\nBooks:")
        for b in summary["books"]:
            print(
                f"  - {b['book_id']}: total={b['total']} (done={b['done']}, pending={b['pending']}, "
                f"corrupt={b['corrupt']}, spine={b['skipped_spine']}, priority_index={b['priority_pages']})"
            )
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    data_dir = resolve_data_dir(args.data_dir)
    db_path = resolve_db_path(args.db)
    profile = get_profile(args.profile)
    db = ArchiveDB(db_path)

    engine = create_vlm_engine(
        profile,
        backend=args.backend,
        model_id=args.model,
        api_base=args.api_base,
        concurrency=args.concurrency,
    )
    try:
        stats = run_scan_pipeline(
            db,
            data_dir,
            engine,
            profile,
            batch_size=args.batch_size,
            limit=args.limit,
            book_id=args.book,
            include_errors=args.retry_errors,
            file_filters=args.files,
            person_a=args.person_a,
            person_b=args.person_b,
        )
    finally:
        engine.close()

    print(
        f"\nScan finished: processed={stats['processed']} done={stats['done']} "
        f"corrupt={stats['corrupt']} skipped_spine={stats['skipped_spine']} "
        f"errors={stats['errors']} alerts={len(stats['alerts'])}"
    )
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    db_path = resolve_db_path(args.db)
    db = ArchiveDB(db_path)
    pages = db.get_done_pages_for_search()
    t0 = time.perf_counter()
    hits = search_pages(pages, args.person_a, args.person_b, sensitivity=args.sensitivity)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    shown = hits[: args.top] if args.top else hits
    print(
        f"Searched {len(pages)} indexed pages in {elapsed_ms:.1f} ms — "
        f"found {len(hits)} candidate(s) for '{args.person_a}' & '{args.person_b}'"
    )
    for idx, h in enumerate(shown, start=1):
        xp = f" + {h.second_rel_path}" if h.is_cross_page else ""
        print(
            f"{idx:2d}. [T{h.tier}] score={h.joint_score:.3f} (A={h.score_a:.2f}, B={h.score_b:.2f}) "
            f"| {h.book_id} | {h.rel_path}{xp} | A='{h.matched_span_a}' B='{h.matched_span_b}'"
        )

    if args.export:
        export_path = Path(args.export)
        export_search_report(
            hits,
            export_path,
            person_a=args.person_a,
            person_b=args.person_b,
            elapsed_ms=elapsed_ms,
        )
        print(f"Exported report to {export_path}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    data_dir = resolve_data_dir(args.data_dir)
    db_path = resolve_db_path(args.db)
    profile = get_profile(args.profile)
    db = ArchiveDB(db_path)

    engine = create_vlm_engine(
        profile,
        backend=args.backend,
        model_id=args.model,
        api_base=args.api_base,
        concurrency=args.concurrency,
    )
    try:
        if args.page_id is not None:
            res = verify_single_page(
                db,
                data_dir,
                engine,
                profile,
                args.page_id,
                person_a=args.person_a,
                person_b=args.person_b,
            )
            print(f"Verified page {res['page_id']} ({res['rel_path']}) across {res['regions_verified']}")
        else:
            def _cb(i: int, total: int, res: dict[str, Any]) -> None:
                print(f"[{i}/{total}] Verified page {res['page_id']} ({res['rel_path']})")

            results = verify_top_candidates(
                db,
                data_dir,
                engine,
                profile,
                person_a=args.person_a,
                person_b=args.person_b,
                top_k=args.top,
                progress_callback=_cb,
            )
            print(f"Stage-3 verification complete: {len(results)} page(s) verified.")
    finally:
        engine.close()
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from archivos_search.server import create_app

    data_dir = resolve_data_dir(args.data_dir)
    db_path = resolve_db_path(args.db)
    app = create_app(
        data_dir=data_dir,
        db_path=db_path,
        default_profile=args.profile,
        default_backend=args.backend,
        default_api_base=args.api_base,
        default_model=args.model,
    )
    print(f"Serving archivos_search inspector at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="archivos-search",
        description="Local archival marriage & genealogical VLM search and inspector.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data-dir", type=str, default=None, help="Path to archive data folder (default: ./data)")
        p.add_argument("--db", type=str, default=None, help="Path to SQLite database (default: ./archivos_claudia.db)")
        p.add_argument("--profile", type=str, default=None, help="Hardware profile: 5090 (default), 5090-vllm, 3060")

    p_status = sub.add_parser("status", help="Show archive discovery, book stats, GPU & profile info")
    _add_common(p_status)
    p_status.set_defaults(func=_cmd_status)

    p_scan = sub.add_parser("scan", help="Run resumable VLM indexing (indexes first)")
    _add_common(p_scan)
    p_scan.add_argument("--backend", choices=["hf", "openai", "mock"], default=None, help="VLM backend override")
    p_scan.add_argument("--model", type=str, default=None, help="Model ID override")
    p_scan.add_argument("--api-base", type=str, default=None, help="OpenAI/vLLM base URL")
    p_scan.add_argument("--batch-size", type=int, default=None, help="Pages per VLM batch")
    p_scan.add_argument("--concurrency", type=int, default=None, help="Concurrent requests for openai backend")
    p_scan.add_argument("--limit", type=int, default=None, help="Maximum number of pending pages to process")
    p_scan.add_argument("--book", type=str, default=None, help="Restrict scan to one canonical book_id")
    p_scan.add_argument("--files", nargs="+", default=None, help="Only scan pages whose rel_path matches any substring")
    p_scan.add_argument("--retry-errors", action="store_true", help="Re-queue previously errored pages")
    p_scan.add_argument("--person-a", type=str, default=DEFAULT_PERSON_A, help="Alert target Person A")
    p_scan.add_argument("--person-b", type=str, default=DEFAULT_PERSON_B, help="Alert target Person B")
    p_scan.set_defaults(func=_cmd_scan)

    p_search = sub.add_parser("search", help="Run sub-50ms Spanish paleographic couple search")
    _add_common(p_search)
    p_search.add_argument("--person-a", type=str, default=DEFAULT_PERSON_A, help="Person A name")
    p_search.add_argument("--person-b", type=str, default=DEFAULT_PERSON_B, help="Person B name")
    p_search.add_argument(
        "--sensitivity",
        choices=["strict", "balanced", "remotely_similar"],
        default="remotely_similar",
        help="Match tier sensitivity",
    )
    p_search.add_argument("--top", type=int, default=50, help="Max results to display in terminal")
    p_search.add_argument("--export", type=str, default=None, help="Export results to .md or .json")
    p_search.set_defaults(func=_cmd_search)

    p_verify = sub.add_parser("verify", help="Run Stage-3 cropped high-res paleographic verification")
    _add_common(p_verify)
    p_verify.add_argument("--backend", choices=["hf", "openai", "mock"], default=None)
    p_verify.add_argument("--model", type=str, default=None)
    p_verify.add_argument("--api-base", type=str, default=None)
    p_verify.add_argument("--concurrency", type=int, default=None)
    p_verify.add_argument("--top", type=int, default=25, help="Top K search hits to verify")
    p_verify.add_argument("--page-id", type=int, default=None, help="Verify one specific page ID")
    p_verify.add_argument("--person-a", type=str, default=DEFAULT_PERSON_A)
    p_verify.add_argument("--person-b", type=str, default=DEFAULT_PERSON_B)
    p_verify.set_defaults(func=_cmd_verify)

    p_serve = sub.add_parser("serve", help="Launch offline-ready FastAPI web inspector")
    _add_common(p_serve)
    p_serve.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (use 0.0.0.0 for SSH/LAN)")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.add_argument("--backend", choices=["hf", "openai", "mock"], default=None)
    p_serve.add_argument("--model", type=str, default=None)
    p_serve.add_argument("--api-base", type=str, default=None)
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
