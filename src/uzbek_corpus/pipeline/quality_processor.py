"""
Incremental, non-intrusive page-level deterministic post-processing and quality
triage pipeline.

Reads `qwen_production_v7_4pages.sqlite` strictly READ-ONLY (`?mode=ro`) and
persists all page-level evaluations, deterministic candidate outputs,
transformation logs, and incremental recovery queue items into its own
dedicated SQLite checkpoint (`quality_pipeline_v1.sqlite`) and candidate
directory (`processed/quality_candidates_v1/`).

Never modifies original PDFs, OCR outputs, or immutable Qwen result.json files,
and never contends with the active production correction worker.
"""

import argparse
import hashlib
import json
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from uzbek_corpus.config import (
    DB,
    QUALITY_CANDIDATES_DIR,
    QUALITY_DB,
    QUALITY_LOCK,
    REPORTS_DIR,
)
from uzbek_corpus.db import connect_ro, exclusive_lock
from uzbek_corpus.storage import atomic_json, load_ocr
from uzbek_corpus.validators.quality_gate import evaluate_page_quality

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS processed_jobs (
    job_id TEXT PRIMARY KEY,
    document_sha256 TEXT NOT NULL,
    source TEXT NOT NULL,
    page_count INTEGER NOT NULL,
    original_status TEXT NOT NULL,
    processed_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS page_quality (
    page_key TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    document_sha256 TEXT NOT NULL,
    source TEXT NOT NULL,
    pdf_path TEXT NOT NULL,
    ocr_json_path TEXT NOT NULL,
    page INTEGER NOT NULL,
    original_flagged INTEGER NOT NULL,
    metadata_only INTEGER NOT NULL,
    route TEXT NOT NULL,
    layout_v2 TEXT,
    structural_valid INTEGER NOT NULL,
    source_verified INTEGER NOT NULL,
    candidate_status TEXT NOT NULL,
    original_reasons_json TEXT NOT NULL,
    remaining_reasons_json TEXT NOT NULL,
    cleared_reasons_json TEXT NOT NULL,
    transformations_json TEXT NOT NULL,
    formula_crops_json TEXT NOT NULL,
    candidate_path TEXT,
    content_sha256 TEXT,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_pq_route ON page_quality(route);
CREATE INDEX IF NOT EXISTS idx_pq_doc_page ON page_quality(document_sha256, page);
CREATE INDEX IF NOT EXISTS idx_pq_job ON page_quality(job_id);
CREATE INDEX IF NOT EXISTS idx_pq_status ON page_quality(candidate_status);

CREATE TABLE IF NOT EXISTS recovery_queue_v2 (
    recovery_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    document_sha256 TEXT NOT NULL,
    source TEXT NOT NULL,
    pdf_path TEXT NOT NULL,
    ocr_json_path TEXT NOT NULL,
    page INTEGER NOT NULL,
    route TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 50,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    details_json TEXT NOT NULL,
    formula_crops_json TEXT NOT NULL,
    output_path TEXT,
    error TEXT,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_rq2_route_status ON recovery_queue_v2(route, status);
CREATE INDEX IF NOT EXISTS idx_rq2_job_page ON recovery_queue_v2(job_id, page);

CREATE TABLE IF NOT EXISTS flag_counts (
    bucket TEXT NOT NULL,
    reason TEXT NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (bucket, reason)
);

CREATE TABLE IF NOT EXISTS pipeline_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

ROUTE_PRIORITY = {
    "QUARANTINE": 10,
    "VISION_RECOVERY": 20,
    "SOURCE_VERIFICATION": 30,
    "TEXT_RECOVERY": 40,
    "CROSS_PAGE_RECONCILIATION": 50,
}

ACTIONABLE_ROUTES = set(ROUTE_PRIORITY.keys())


def init_quality_db(db_path=QUALITY_DB):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(Path(db_path).resolve().as_uri(), uri=True, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.executescript(SCHEMA_SQL)
    # Non-destructive schema migration for Section 3/10/12/20 columns
    existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(page_quality)").fetchall()}
    migrations = [
        ("content_type", "TEXT DEFAULT 'prose'"),
        ("scripts_json", "TEXT DEFAULT '[]'"),
        ("canonical_status", "TEXT DEFAULT 'STRUCTURALLY_VALID'"),
        ("error_categories_json", "TEXT DEFAULT '{}'"),
        ("structure_counts_json", "TEXT DEFAULT '{}'"),
        ("block_counts_json", "TEXT DEFAULT '{}'"),
        ("scientific_counts_json", "TEXT DEFAULT '{}'"),
        ("chemical_counts_json", "TEXT DEFAULT '{}'"),
        ("source_model_id", "TEXT DEFAULT ''"),
    ]
    for col, col_def in migrations:
        if col not in existing_cols:
            conn.execute(f"ALTER TABLE page_quality ADD COLUMN {col} {col_def}")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pq_canonical ON page_quality(canonical_status)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pq_ctype ON page_quality(content_type)")
    conn.commit()
    return conn


def _page_key(job_id, page):
    return f"{job_id}:{page}"


def _recovery_id(job_id, page):
    identity = json.dumps([job_id, page, "quality_v2"])
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _content_sha256(page_obj):
    raw = json.dumps(page_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _candidate_status_for_route(route, source_verified):
    if route == "QUARANTINE":
        return "quarantined"
    if route in {"CLEAN_CANDIDATE", "DETERMINISTIC_FIX"}:
        return "source_verified" if source_verified else "structurally_valid"
    return "unresolved"


def _evaluate_single_job(job, write_candidates=True):
    """
    Worker function: reads immutable Qwen result.json + OCR JSON, runs
    deterministic post-processing & improved page-level quality gate,
    and optionally persists post-processed candidates separately.
    """
    job_id = job["job_id"]
    pids = json.loads(job["page_ids"])
    out_path = job["output_path"]
    ocr_path = job["ocr_json_path"]
    job_error = job["error"]

    # Handle pre-inference jobs (EMPTY_PAGE_VERIFICATION / DYNAMIC_SPLIT_REQUIRED)
    if not out_path:
        if job_error not in {"EMPTY_PAGE_VERIFICATION", "DYNAMIC_SPLIT_REQUIRED"}:
            return None
        page_rows = []
        rec_rows = []
        for pid in pids:
            rem = [{"page": pid, "reason": job_error}]
            page_rows.append({
                "page_key": _page_key(job_id, pid),
                "job_id": job_id,
                "document_sha256": job["document_sha256"],
                "source": job["source"],
                "pdf_path": job["pdf_path"],
                "ocr_json_path": ocr_path,
                "page": pid,
                "original_flagged": 1,
                "metadata_only": 0,
                "route": "SOURCE_VERIFICATION",
                "layout_v2": "PRE_FLAGGED",
                "structural_valid": 0,
                "source_verified": 0,
                "candidate_status": "unresolved",
                "content_type": "pre_flagged",
                "scripts": [],
                "canonical_status": "SOURCE_VERIFICATION_REQUIRED",
                "error_categories": {},
                "original_reasons": [job_error],
                "remaining_reasons": [job_error],
                "cleared_reasons": [],
                "transformations": [],
                "formula_crops": [],
                "candidate_path": None,
                "content_sha256": None,
            })
            rec_rows.append({
                "recovery_id": _recovery_id(job_id, pid),
                "job_id": job_id,
                "document_sha256": job["document_sha256"],
                "source": job["source"],
                "pdf_path": job["pdf_path"],
                "ocr_json_path": ocr_path,
                "page": pid,
                "route": "SOURCE_VERIFICATION",
                "priority": ROUTE_PRIORITY["SOURCE_VERIFICATION"],
                "details": rem,
                "formula_crops": [],
            })
        return {
            "job": job,
            "page_rows": page_rows,
            "rec_rows": rec_rows,
        }

    p = Path(out_path)
    if not p.is_file():
        return None

    try:
        res = json.loads(p.read_text(encoding="utf-8"))
        ocr_pages = load_ocr(ocr_path)
    except Exception:
        return None

    recorded_model = str(
        res.get("served_model_id") or res.get("inference_model_id") or res.get("model") or ""
    ).strip()

    flags_by_pg = {}
    for f in (res.get("flags") or []):
        flags_by_pg.setdefault(f.get("page"), []).append(f)

    arts_by_pg = {}
    for a in (res.get("preprocessing_artifacts") or []):
        arts_by_pg.setdefault(a.get("page"), []).append(a)

    page_rows = []
    rec_rows = []
    candidate_pages = {}
    any_transformed = False

    for pg_obj in (res.get("corrected") or {}).get("pages", []):
        pid = pg_obj["page"]
        pflags = flags_by_pg.get(pid, [])
        parts = arts_by_pg.get(pid, [])
        ocr_pg = ocr_pages.get(pid)

        ev = evaluate_page_quality(
            pg_obj,
            pflags,
            ocr_page=ocr_pg,
            removed_artifacts=parts,
        )

        rem_reasons = sorted({f["reason"] for f in ev["remaining_flags"]})
        clr_reasons = sorted({c["reason"] for c in ev["cleared_false_positives"]})
        trans_actions = [t["action"] for t in ev["transformations"]]
        if trans_actions:
            any_transformed = True

        route = ev["route"]
        cand_status = _candidate_status_for_route(route, ev["source_verified"])
        sha = _content_sha256(ev["postprocessed_page"])

        candidate_pages[str(pid)] = {
            "page": ev["postprocessed_page"],
            "route": route,
            "candidate_status": cand_status,
            "transformations": ev["transformations"],
            "cleared_false_positives": ev["cleared_false_positives"],
            "remaining_flags": ev["remaining_flags"],
            "layout_v2": ev["layout_v2"],
            "content_sha256": sha,
        }

        blk_counts = Counter(b.get("type", "paragraph") for b in ev["postprocessed_page"].get("blocks", []))

        page_rows.append({
            "page_key": _page_key(job_id, pid),
            "job_id": job_id,
            "document_sha256": job["document_sha256"],
            "source": job["source"],
            "pdf_path": job["pdf_path"],
            "ocr_json_path": ocr_path,
            "page": pid,
            "original_flagged": 1 if pflags else 0,
            "metadata_only": 1 if ev["metadata_only"] else 0,
            "route": route,
            "layout_v2": ev["layout_v2"],
            "structural_valid": 1 if ev["structural_valid"] else 0,
            "source_verified": 1 if ev["source_verified"] else 0,
            "candidate_status": cand_status,
            "content_type": ev["content_type"],
            "scripts": ev["scripts"],
            "canonical_status": ev["canonical_status"],
            "error_categories": ev["error_categories"],
            "structure_counts": ev.get("structure_counts", {}),
            "block_counts": dict(blk_counts),
            "scientific_counts": {
                "is_scientific_page": bool((ev.get("scientific_audit") or {}).get("is_scientific_page", False)),
                **((ev.get("scientific_audit") or {}).get("counts") or {}),
            },
            "chemical_counts": {
                "is_chemical_page": bool((ev.get("chemical_audit") or {}).get("is_chemical_page", False)),
                **((ev.get("chemical_audit") or {}).get("counts") or {}),
            },
            "source_model_id": recorded_model,
            "original_reasons": ev["original_reasons"],
            "remaining_reasons": rem_reasons,
            "cleared_reasons": clr_reasons,
            "transformations": trans_actions,
            "formula_crops": ev["formula_crop_bboxes"],
            "candidate_path": None,
            "content_sha256": sha,
        })

        if route in ACTIONABLE_ROUTES:
            rec_rows.append({
                "recovery_id": _recovery_id(job_id, pid),
                "job_id": job_id,
                "document_sha256": job["document_sha256"],
                "source": job["source"],
                "pdf_path": job["pdf_path"],
                "ocr_json_path": ocr_path,
                "page": pid,
                "route": route,
                "priority": ROUTE_PRIORITY[route],
                "details": ev["grouped_recovery_payload"],
                "formula_crops": ev["formula_crop_bboxes"],
            })

    cand_path_str = None
    if write_candidates and any_transformed and candidate_pages:
        cand_path = QUALITY_CANDIDATES_DIR / job_id[:2] / f"{job_id}.json"
        atomic_json(
            cand_path,
            {
                "job_id": job_id,
                "document_sha256": job["document_sha256"],
                "source": job["source"],
                "source_result_path": out_path,
                "pages": candidate_pages,
            },
            fsync=False,
        )
        cand_path_str = str(cand_path)
        for pr in page_rows:
            if pr["transformations"]:
                pr["candidate_path"] = cand_path_str

    return {
        "job": job,
        "page_rows": page_rows,
        "rec_rows": rec_rows,
    }


def reconcile_cross_page_boundaries(qconn):
    """
    Deterministic cross-page reconciliation pass over pages routed strictly to
    CROSS_PAGE_RECONCILIATION. Checks whether the adjacent consecutive page
    (page - 1 or page + 1 of the SAME document_sha256) exists in page_quality
    and has structural_valid=1 (no missing/quarantined gap).
    Never invents text or bridges missing pages.
    """
    rows = qconn.execute("""
        SELECT page_key, job_id, document_sha256, page, remaining_reasons_json
        FROM page_quality
        WHERE route = 'CROSS_PAGE_RECONCILIATION'
    """).fetchall()
    if not rows:
        return 0

    resolved = 0
    for page_key, job_id, doc_sha, page_num, rem_json in rows:
        neighbors = qconn.execute("""
            SELECT page, candidate_status
            FROM page_quality
            WHERE document_sha256 = ?
              AND page IN (?, ?)
        """, (doc_sha, page_num - 1, page_num + 1)).fetchall()

        valid_neighbors = {
            pg for pg, st in neighbors if st in {"structurally_valid", "source_verified", "final_approved"}
        }
        # Only reconcile when at least one immediate consecutive neighbor is present and structurally valid
        if (page_num - 1 in valid_neighbors) or (page_num + 1 in valid_neighbors):
            qconn.execute("""
                UPDATE page_quality
                SET route = 'DETERMINISTIC_FIX',
                    candidate_status = 'structurally_valid',
                    canonical_status = 'DETERMINISTICALLY_RESOLVED',
                    updated_at = CURRENT_TIMESTAMP
                WHERE page_key = ?
            """, (page_key,))
            qconn.execute("""
                UPDATE recovery_queue_v2
                SET status = 'reconciled_cross_page',
                    updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ? AND page = ? AND route = 'CROSS_PAGE_RECONCILIATION'
            """, (job_id, page_num))
            resolved += 1

    qconn.commit()
    return resolved


def rebuild_summary_tables(qconn, prod_tokens_per_page=None, elapsed_sec=0.0):
    """
    Refresh persistent summary tables in `quality_pipeline_v1.sqlite` so the
    live web dashboard reads exact page-level metrics in <2 ms without scanning files.
    """
    # Recompute exact flag_counts & Section 20 granular metrics from page_quality (fast in-SQLite scan)
    orig_counts = Counter()
    rem_counts = Counter()
    clr_counts = Counter()
    trans_counts = Counter()
    err_cat_counts = Counter()
    multi_flag_pages = 0

    # Section 20 granular counters
    sec20 = {
        "unicode_corrupted_pages": 0,
        "unicode_repaired_deterministically": 0,
        "unicode_source_recovered": 0,
        "unicode_unresolved": 0,
        "formula_blocks_detected": 0,
        "formula_corrupted_pages": 0,
        "invalid_latex_blocks": 0,
        "formulas_recovered": 0,
        "formulas_source_verified": 0,
        "tables_detected": 0,
        "tables_corrupted": 0,
        "tables_misaligned": 0,
        "tables_recovered": 0,
        "tables_source_verified": 0,
        "true_section_headings": 0,
        "false_headings_corrected": 0,
        "captions_reclassified": 0,
    }
    _UNI_REASONS = {
        "UNICODE_REPLACEMENT", "REPLACEMENT_CHARACTER", "PRIVATE_USE_CHARACTER",
        "CONTROL_CHARACTER", "INVALID_CONTROL_CHARACTER", "MOJIBAKE_CORRUPTION",
        "INVISIBLE_CHARACTER_CORRUPTION", "SYMBOL_FONT_PUA_MATH", "FORMULA_UNICODE_CORRUPTION",
    }
    _LATEX_REASONS = {
        "UNBALANCED_DISPLAY_MATH", "UNBALANCED_INLINE_MATH", "UNBALANCED_MATH_BRACES",
        "UNBALANCED_LATEX_ENVIRONMENT", "UNBALANCED_LEFT_RIGHT", "INCOMPLETE_LATEX_FRAC",
        "INCOMPLETE_LATEX_COMMAND", "MISSING_SCRIPT_ARGUMENT", "REPEATED_FORMULA_FRAGMENT",
        "CORRUPTED_MATH_OPERATOR", "CORRUPTED_FORMULA_SYMBOLS", "INVALID_LATEX_ESCAPE",
        "EMPTY_MATH_EXPRESSION", "PROSE_INSIDE_MATH_DELIMITERS",
    }
    _TABLE_MISALIGN_REASONS = {
        "TABLE_ROW_ALIGNMENT_REVIEW", "TABLE_HEADER_SPLIT_ERROR", "TABLE_MISPLACED_CELL_COLUMN",
        "TABLE_MERGED_CELL_REVIEW", "MARKDOWN_TABLE_REVIEW",
    }

    # Section 15 Scientific Content Integrity Panel counters
    sci_panel = {
        "scientific_pages_audited": 0,
        "math_expressions_detected": 0,
        "corrupted_formulas_detected": 0,
        "invalid_latex_expressions": 0,
        "corrupted_measurement_units": 0,
        "chemical_formula_errors": 0,
        "numerical_discrepancies": 0,
        "scientific_notation_errors": 0,
        "incomplete_exercise_content": 0,
        "deterministically_repaired": 0,
        "source_verified_repairs": 0,
        "text_recovery_pending": 0,
        "vision_recovery_pending": 0,
        "recovery_completed": 0,
        "remaining_unresolved": 0,
        "sections_blocked_from_export": 0,
    }

    # Section 11 Chemical Content & Molecular Structure Panel counters
    chem_panel = {
        "chemical_regions_detected": 0,
        "molecular_structures_detected": 0,
        "chemical_formulas_detected": 0,
        "reaction_schemes_detected": 0,
        "fragmented_molecular_structures": 0,
        "chemical_recovery_pending": 0,
        "chemical_recovery_completed": 0,
        "source_verified_chemical_structures": 0,
        "unresolved_chemical_regions": 0,
        "sections_blocked_from_export": 0,
    }
    layout_panel = {
        "mixed_layout_pages": 0,
        "borderless_tables_detected": 0,
        "reading_order_corruption_detected": 0,
        "deterministically_reconstructed_regions": 0,
        "vision_recovery_completed": 0,
        "source_verified_layouts": 0,
        "missing_model_provenance": 0,
        "remaining_unresolved_layout_errors": 0,
    }
    _LAYOUT_ERR_REASONS = {
        "READING_ORDER_REVIEW",
        "HORIZONTAL_COLUMN_MERGE_REVIEW",
        "MIXED_LAYOUT_READING_ORDER_CORRUPTION",
        "BORDERLESS_TABLE_DETECTED",
        "PARALLEL_QA_INTERLEAVED",
        "PROBABLE_MISSED_TABLE",
    }
    _BORDERLESS_REASONS = {
        "BORDERLESS_TABLE_DETECTED",
        "PARALLEL_QA_INTERLEAVED",
        "PROBABLE_MISSED_TABLE",
    }

    for o_j, r_j, c_j, t_j, ec_j, sc_j, bc_j, sci_j, ch_j, sv, ctype, rt, cst, lv2, smodel in qconn.execute("""
        SELECT original_reasons_json, remaining_reasons_json,
               cleared_reasons_json, transformations_json,
               COALESCE(error_categories_json, '{}'),
               COALESCE(structure_counts_json, '{}'),
               COALESCE(block_counts_json, '{}'),
               COALESCE(scientific_counts_json, '{}'),
               COALESCE(chemical_counts_json, '{}'),
               source_verified, COALESCE(content_type, 'prose'),
               route, candidate_status, COALESCE(layout_v2, ''), COALESCE(source_model_id, '')
        FROM page_quality
    """):
        o_list = json.loads(o_j)
        r_list = json.loads(r_j)
        c_list = json.loads(c_j)
        t_list = json.loads(t_j)
        ec_map = json.loads(ec_j) if ec_j else {}
        sc_map = json.loads(sc_j) if sc_j else {}
        bc_map = json.loads(bc_j) if bc_j else {}
        sci_map = json.loads(sci_j) if sci_j else {}
        ch_map = json.loads(ch_j) if ch_j else {}
        if len(o_list) >= 2:
            multi_flag_pages += 1
        for x in o_list:
            orig_counts[x] += 1
        for x in r_list:
            rem_counts[x] += 1
        for x in c_list:
            clr_counts[x] += 1
        t_set = set(t_list)
        for x in t_set:
            trans_counts[x] += 1
        for k, v in ec_map.items():
            if v:
                err_cat_counts[k] += 1

        # Section 20 aggregates
        r_set = set(r_list)
        o_set = set(o_list)
        had_uni = bool((r_set | o_set) & _UNI_REASONS) or ("SYMBOL_FONT_PUA_DECODED" in t_set)
        if had_uni:
            sec20["unicode_corrupted_pages"] += 1
            if not (r_set & _UNI_REASONS):
                if sv:
                    sec20["unicode_source_recovered"] += 1
                else:
                    sec20["unicode_repaired_deterministically"] += 1
            else:
                sec20["unicode_unresolved"] += 1

        f_cnt = int(bc_map.get("formula", 0))
        if f_cnt > 0:
            sec20["formula_blocks_detected"] += f_cnt
        if ec_map.get("formula_error") or (r_set & _LATEX_REASONS):
            sec20["formula_corrupted_pages"] += 1
        if r_set & _LATEX_REASONS:
            sec20["invalid_latex_blocks"] += 1
        if sv and (f_cnt > 0 or ctype in {"formula", "scientific"}):
            sec20["formulas_recovered"] += 1
            sec20["formulas_source_verified"] += 1

        t_cnt = int(bc_map.get("table", 0))
        if t_cnt > 0:
            sec20["tables_detected"] += t_cnt
        if ec_map.get("table_error"):
            sec20["tables_corrupted"] += 1
        if r_set & _TABLE_MISALIGN_REASONS:
            sec20["tables_misaligned"] += 1
        if sv and (t_cnt > 0 or ctype == "table"):
            sec20["tables_recovered"] += 1
            sec20["tables_source_verified"] += 1

        sec20["true_section_headings"] += int(sc_map.get("true_section_headings", 0))
        sec20["false_headings_corrected"] += int(sc_map.get("false_headings_corrected", 0))
        sec20["captions_reclassified"] += int(sc_map.get("captions_reclassified", 0))

        # Section 15 Scientific Content Integrity Panel aggregation
        is_sci = bool(sci_map.get("is_scientific_page")) or (ctype in {"formula", "scientific"}) or bool(ec_map.get("formula_error")) or bool(ec_map.get("unit_error")) or bool(ec_map.get("chemical_error")) or bool(ec_map.get("scientific_notation_error"))
        if is_sci:
            sci_panel["scientific_pages_audited"] += 1
            sci_panel["math_expressions_detected"] += int(sci_map.get("math_expressions_detected", f_cnt))
            if ec_map.get("formula_error") or int(sci_map.get("corrupted_formulas", 0)) > 0:
                sci_panel["corrupted_formulas_detected"] += 1
            if (r_set & _LATEX_REASONS) or int(sci_map.get("invalid_latex_expressions", 0)) > 0:
                sci_panel["invalid_latex_expressions"] += 1
            if ec_map.get("unit_error") or int(sci_map.get("corrupted_measurement_units", 0)) > 0:
                sci_panel["corrupted_measurement_units"] += 1
            if ec_map.get("chemical_error") or int(sci_map.get("chemical_formula_errors", 0)) > 0:
                sci_panel["chemical_formula_errors"] += 1
            if ("NUMBER_REVIEW" in r_set) or int(sci_map.get("numerical_discrepancies", 0)) > 0:
                sci_panel["numerical_discrepancies"] += 1
            if ec_map.get("scientific_notation_error") or int(sci_map.get("scientific_notation_errors", 0)) > 0:
                sci_panel["scientific_notation_errors"] += 1
            if ec_map.get("exercise_completeness_error") or int(sci_map.get("incomplete_exercise_content", 0)) > 0:
                sci_panel["incomplete_exercise_content"] += 1
            if rt == "DETERMINISTIC_FIX":
                sci_panel["deterministically_repaired"] += 1
            if sv:
                sci_panel["source_verified_repairs"] += 1
                sci_panel["recovery_completed"] += 1
            if rt == "TEXT_RECOVERY":
                sci_panel["text_recovery_pending"] += 1
            elif rt == "VISION_RECOVERY":
                sci_panel["vision_recovery_pending"] += 1
            if cst in {"unresolved", "quarantined"}:
                sci_panel["remaining_unresolved"] += 1
                sci_panel["sections_blocked_from_export"] += 1

        # Section 11 Chemical Content & Molecular Structure Panel aggregation
        is_chem = bool(ch_map.get("is_chemical_page")) or bool(ec_map.get("chemical_error")) or bool(r_set & {"FRAGMENTED_MOLECULAR_STRUCTURE", "MISCLASSIFIED_CHEMICAL_LABEL", "INVALID_SMILES_SYNTAX"})
        if is_chem:
            chem_panel["chemical_regions_detected"] += max(1, int(ch_map.get("chemical_regions_detected", 0)))
            chem_panel["molecular_structures_detected"] += int(ch_map.get("molecular_structures_detected", 0))
            chem_panel["chemical_formulas_detected"] += int(ch_map.get("chemical_formulas_detected", 0))
            chem_panel["reaction_schemes_detected"] += int(ch_map.get("reaction_schemes_detected", 0))
            if int(ch_map.get("fragmented_molecular_structures", 0)) > 0 or ("FRAGMENTED_MOLECULAR_STRUCTURE" in r_set):
                chem_panel["fragmented_molecular_structures"] += max(1, int(ch_map.get("fragmented_molecular_structures", 0)))
            if sv:
                chem_panel["chemical_recovery_completed"] += 1
                chem_panel["source_verified_chemical_structures"] += max(1, int(ch_map.get("reaction_schemes_detected", 0)) + int(ch_map.get("molecular_structures_detected", 0)))
            elif rt in {"VISION_RECOVERY", "TEXT_RECOVERY", "SOURCE_VERIFICATION"}:
                chem_panel["chemical_recovery_pending"] += 1
            if cst in {"unresolved", "quarantined"}:
                chem_panel["unresolved_chemical_regions"] += 1
                chem_panel["sections_blocked_from_export"] += 1

        # Mixed-Layout, Borderless Tables & Model Provenance panel aggregates
        all_reasons = r_set | o_set
        is_mixed_pg = lv2 in {"MIXED_LAYOUT", "MULTI_COLUMN", "POETRY_MULTI_COLUMN"} or ("MIXED_LAYOUT_READING_ORDER_CORRUPTION" in all_reasons)
        has_ro_err = bool(all_reasons & {"HORIZONTAL_COLUMN_MERGE_REVIEW", "READING_ORDER_REVIEW", "MIXED_LAYOUT_READING_ORDER_CORRUPTION"})
        has_borderless = bool(all_reasons & _BORDERLESS_REASONS)
        if is_mixed_pg:
            layout_panel["mixed_layout_pages"] += 1
        if has_borderless:
            layout_panel["borderless_tables_detected"] += 1
        if has_ro_err:
            layout_panel["reading_order_corruption_detected"] += 1
        if any("NATIVE_PDF_MIXED_LAYOUT" in t or "NATIVE_PDF_ENGINEERING" in t or "COLUMN" in t for t in t_set) or (
            (is_mixed_pg or has_ro_err) and not (r_set & _LAYOUT_ERR_REASONS)
        ):
            layout_panel["deterministically_reconstructed_regions"] += 1
        if (is_mixed_pg or has_ro_err or has_borderless) and sv:
            layout_panel["source_verified_layouts"] += 1
        if (is_mixed_pg or has_ro_err or has_borderless) and (r_set & _LAYOUT_ERR_REASONS) and cst in {"unresolved", "quarantined"}:
            layout_panel["remaining_unresolved_layout_errors"] += 1
        if not smodel:
            layout_panel["missing_model_provenance"] += 1

    qconn.execute("DELETE FROM flag_counts")
    rows_to_insert = []
    for bucket, ctr in (
        ("original", orig_counts),
        ("remaining", rem_counts),
        ("cleared", clr_counts),
        ("transformation", trans_counts),
        ("error_category", err_cat_counts),
    ):
        for reason, cnt in ctr.items():
            rows_to_insert.append((bucket, reason, cnt))
    qconn.executemany(
        "INSERT INTO flag_counts (bucket, reason, page_count) VALUES (?, ?, ?)",
        rows_to_insert,
    )

    total_pages = qconn.execute("SELECT COUNT(*) FROM page_quality").fetchone()[0]
    total_jobs = qconn.execute("SELECT COUNT(*) FROM processed_jobs").fetchone()[0]
    orig_flagged = qconn.execute("SELECT COUNT(*) FROM page_quality WHERE original_flagged = 1").fetchone()[0]
    unflagged = total_pages - orig_flagged
    meta_only = qconn.execute("SELECT COUNT(*) FROM page_quality WHERE metadata_only = 1").fetchone()[0]

    routes = dict(qconn.execute("SELECT route, COUNT(*) FROM page_quality GROUP BY route").fetchall())
    statuses = dict(qconn.execute("SELECT candidate_status, COUNT(*) FROM page_quality GROUP BY candidate_status").fetchall())
    canonical_statuses = dict(qconn.execute("SELECT canonical_status, COUNT(*) FROM page_quality GROUP BY canonical_status").fetchall())
    content_types = dict(qconn.execute("SELECT content_type, COUNT(*) FROM page_quality GROUP BY content_type").fetchall())
    rec_statuses = dict(qconn.execute("SELECT status, COUNT(*) FROM recovery_queue_v2 GROUP BY status").fetchall())
    vis_done = qconn.execute(
        "SELECT COUNT(*) FROM recovery_queue_v2 WHERE status = 'completed' AND route = 'VISION_RECOVERY'"
    ).fetchone()[0]
    layout_panel["vision_recovery_completed"] = int(vis_done)

    # Additional API tokens consumed by downstream recovery (column_recovery_results if present)
    extra_api_in = 0
    extra_api_out = 0
    try:
        r_tok = qconn.execute(
            "SELECT COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0) FROM column_recovery_results"
        ).fetchone()
        if r_tok:
            extra_api_in, extra_api_out = r_tok[0], r_tok[1]
    except sqlite3.OperationalError:
        pass

    avoided_api_pages = qconn.execute("""
        SELECT COUNT(*) FROM page_quality
        WHERE original_flagged = 1
          AND route IN ('CLEAN_CANDIDATE', 'DETERMINISTIC_FIX')
    """).fetchone()[0]

    meta_updates = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "evaluated_jobs": str(total_jobs),
        "evaluated_pages": str(total_pages),
        "original_flagged_pages": str(orig_flagged),
        "original_unflagged_pages": str(unflagged),
        "multi_flag_pages": str(multi_flag_pages),
        "metadata_only_pages": str(meta_only),
        "avoided_api_pages": str(avoided_api_pages),
        "routes_json": json.dumps(routes),
        "candidate_statuses_json": json.dumps(statuses),
        "canonical_statuses_json": json.dumps(canonical_statuses),
        "content_types_json": json.dumps(content_types),
        "error_categories_json": json.dumps(dict(err_cat_counts)),
        "section20_metrics_json": json.dumps(sec20),
        "scientific_panel_json": json.dumps(sci_panel),
        "chemical_panel_json": json.dumps(chem_panel),
        "layout_panel_json": json.dumps(layout_panel),
        "recovery_queue_statuses_json": json.dumps(rec_statuses),
        "additional_api_input_tokens": str(extra_api_in),
        "additional_api_output_tokens": str(extra_api_out),
        "last_run_elapsed_sec": str(round(elapsed_sec, 2)),
    }
    if prod_tokens_per_page:
        avg_in, avg_out = prod_tokens_per_page
        meta_updates["avg_input_tokens_per_page"] = str(round(avg_in, 1))
        meta_updates["avg_output_tokens_per_page"] = str(round(avg_out, 1))
        meta_updates["est_avoided_input_tokens"] = str(int(avoided_api_pages * avg_in))
        meta_updates["est_avoided_output_tokens"] = str(int(avoided_api_pages * avg_out))

    qconn.executemany(
        "INSERT OR REPLACE INTO pipeline_meta (key, value) VALUES (?, ?)",
        list(meta_updates.items()),
    )
    qconn.commit()

    return {
        "evaluated_jobs": total_jobs,
        "evaluated_pages": total_pages,
        "original_flagged_pages": orig_flagged,
        "original_unflagged_pages": unflagged,
        "multi_flag_pages": multi_flag_pages,
        "metadata_only_pages": meta_only,
        "avoided_api_pages": avoided_api_pages,
        "routes": routes,
        "candidate_statuses": statuses,
        "canonical_statuses": canonical_statuses,
        "content_types": content_types,
        "error_categories": dict(err_cat_counts),
        "recovery_queue_statuses": rec_statuses,
        "top_original_flags": dict(orig_counts.most_common(15)),
        "top_remaining_flags": dict(rem_counts.most_common(15)),
        "top_cleared_false_positives": dict(clr_counts.most_common(15)),
        "transformations": dict(trans_counts.most_common()),
        "est_avoided_input_tokens": int(meta_updates.get("est_avoided_input_tokens", 0)),
        "est_avoided_output_tokens": int(meta_updates.get("est_avoided_output_tokens", 0)),
    }


def _evaluate_doc_jobs(args):
    """Evaluate all pending jobs belonging to a single document (1 OCR JSON load)."""
    doc_jobs, write_candidates = args
    out = []
    for job in doc_jobs:
        res = _evaluate_single_job(job, write_candidates=write_candidates)
        if res is not None:
            out.append(res)
    return out


def run_incremental_quality_pass(
    limit=0,
    workers=8,
    batch_size=500,
    write_candidates=True,
    reconcile_cross_page=True,
    reprocess_all=False,
    frozen_jobs=None,
):
    started = time.perf_counter()
    qconn = init_quality_db(QUALITY_DB)

    try:
        already_done = (
            set()
            if reprocess_all
            else {r[0] for r in qconn.execute("SELECT job_id FROM processed_jobs")}
        )

        with connect_ro(DB, row_factory=sqlite3.Row) as pconn:
            avg_in, avg_out = pconn.execute("""
                SELECT
                    COALESCE(SUM(input_tokens) * 1.0 / NULLIF(SUM(page_count), 0), 0),
                    COALESCE(SUM(output_tokens) * 1.0 / NULLIF(SUM(page_count), 0), 0)
                FROM correction_jobs
                WHERE status IN ('processed', 'needs_recovery', 'validated')
                  AND output_path IS NOT NULL
            """).fetchone()

            rows = pconn.execute("""
                SELECT job_id, document_sha256, source, pdf_path, ocr_json_path,
                       page_ids, page_count, status, output_path, error
                FROM correction_jobs
                WHERE status IN ('processed', 'needs_recovery', 'validated')
            """).fetchall()

        pending = [dict(r) for r in rows if r["job_id"] not in already_done
                   and (frozen_jobs is None or r["job_id"] in frozen_jobs)]
        if limit > 0:
            pending = pending[:limit]

        # Group pending jobs by document_sha256 so each worker loads each OCR JSON once
        docs_map = defaultdict(list)
        for j in pending:
            docs_map[j["document_sha256"]].append(j)
        doc_groups = [(jlist, write_candidates) for jlist in docs_map.values()]

        print(
            f"[quality_processor] Already evaluated jobs: {len(already_done):,} | "
            f"New jobs: {len(pending):,} ({len(doc_groups):,} docs) | Workers: {workers}",
            flush=True,
        )

        processed_now = 0
        pages_now = 0
        uncommitted = 0

        def _persist_result(res):
            nonlocal processed_now, pages_now, uncommitted
            job = res["job"]
            for pr in res["page_rows"]:
                # Preserve already source-verified page recoveries (never downgrade!)
                existing_sv = qconn.execute(
                    "SELECT source_verified FROM page_quality WHERE page_key = ?",
                    (pr["page_key"],),
                ).fetchone()
                if existing_sv and existing_sv[0] == 1 and not pr["source_verified"]:
                    pages_now += 1
                    continue
                qconn.execute("""
                    INSERT OR REPLACE INTO page_quality (
                        page_key, job_id, document_sha256, source, pdf_path, ocr_json_path,
                        page, original_flagged, metadata_only, route, layout_v2,
                        structural_valid, source_verified, candidate_status,
                        content_type, scripts_json, canonical_status, error_categories_json,
                        structure_counts_json, block_counts_json, scientific_counts_json, chemical_counts_json,
                        source_model_id,
                        original_reasons_json, remaining_reasons_json,
                        cleared_reasons_json, transformations_json,
                        formula_crops_json, candidate_path, content_sha256, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                """, (
                    pr["page_key"],
                    pr["job_id"],
                    pr["document_sha256"],
                    pr["source"],
                    pr["pdf_path"],
                    pr["ocr_json_path"],
                    pr["page"],
                    pr["original_flagged"],
                    pr["metadata_only"],
                    pr["route"],
                    pr["layout_v2"],
                    pr["structural_valid"],
                    pr["source_verified"],
                    pr["candidate_status"],
                    pr.get("content_type", "prose"),
                    json.dumps(pr.get("scripts", []), ensure_ascii=False),
                    pr.get("canonical_status", "STRUCTURALLY_VALID"),
                    json.dumps(pr.get("error_categories", {}), ensure_ascii=False),
                    json.dumps(pr.get("structure_counts", {}), ensure_ascii=False),
                    json.dumps(pr.get("block_counts", {}), ensure_ascii=False),
                    json.dumps(pr.get("scientific_counts", {}), ensure_ascii=False),
                    json.dumps(pr.get("chemical_counts", {}), ensure_ascii=False),
                    pr.get("source_model_id", ""),
                    json.dumps(pr["original_reasons"], ensure_ascii=False),
                    json.dumps(pr["remaining_reasons"], ensure_ascii=False),
                    json.dumps(pr["cleared_reasons"], ensure_ascii=False),
                    json.dumps(pr["transformations"], ensure_ascii=False),
                    json.dumps(pr["formula_crops"], ensure_ascii=False),
                    pr["candidate_path"],
                    pr["content_sha256"],
                ))
                pages_now += 1

            for rr in res["rec_rows"]:
                qconn.execute("""
                    INSERT OR IGNORE INTO recovery_queue_v2 (
                        recovery_id, job_id, document_sha256, source, pdf_path,
                        ocr_json_path, page, route, priority, status, attempts,
                        details_json, formula_crops_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?)
                """, (
                    rr["recovery_id"],
                    rr["job_id"],
                    rr["document_sha256"],
                    rr["source"],
                    rr["pdf_path"],
                    rr["ocr_json_path"],
                    rr["page"],
                    rr["route"],
                    rr["priority"],
                    json.dumps(rr["details"], ensure_ascii=False),
                    json.dumps(rr["formula_crops"], ensure_ascii=False),
                ))

            qconn.execute("""
                INSERT OR REPLACE INTO processed_jobs (
                    job_id, document_sha256, source, page_count, original_status
                ) VALUES (?, ?, ?, ?, ?)
            """, (
                job["job_id"],
                job["document_sha256"],
                job["source"],
                job["page_count"],
                job["status"],
            ))
            processed_now += 1
            uncommitted += 1
            if uncommitted >= batch_size:
                qconn.commit()
                uncommitted = 0

        if doc_groups:
            if workers > 1:
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    for doc_res_list in ex.map(_evaluate_doc_jobs, doc_groups, chunksize=2):
                        for res in doc_res_list:
                            _persist_result(res)
                        if processed_now > 0 and processed_now % 5000 < 50 and uncommitted == 0:
                            el = time.perf_counter() - started
                            rate = pages_now / max(el, 0.01)
                            print(
                                f"[quality_processor] Progress: {processed_now:,}/{len(pending):,} jobs | "
                                f"{pages_now:,} pages ({rate:,.1f} pages/s)",
                                flush=True,
                            )
            else:
                for grp in doc_groups:
                    for res in _evaluate_doc_jobs(grp):
                        _persist_result(res)

        if uncommitted > 0:
            qconn.commit()
            el = time.perf_counter() - started
            rate = pages_now / max(el, 0.01)
            print(
                f"[quality_processor] Completed: {processed_now:,}/{len(pending):,} jobs | "
                f"{pages_now:,} pages ({rate:,.1f} pages/s)",
                flush=True,
            )

        reconciled = 0
        if reconcile_cross_page:
            reconciled = reconcile_cross_page_boundaries(qconn)
            if reconciled:
                print(f"[quality_processor] Cross-page reconciled pages: {reconciled:,}", flush=True)

        elapsed = time.perf_counter() - started
        summary = rebuild_summary_tables(
            qconn,
            prod_tokens_per_page=(avg_in, avg_out),
            elapsed_sec=elapsed,
        )
        # Keep dataset version registry incrementally synced (zero API calls, best-effort)
        try:
            from uzbek_corpus.db import exclusive_lock
            from uzbek_corpus.pipeline.dataset_versioning import REGISTRY_DB, sync_lineage_from_checkpoints

            with exclusive_lock(REGISTRY_DB.parent / "lineage_sync.lock"):
                sync_lineage_from_checkpoints(verify_sample_size=0)
        except Exception:
            pass
        summary["newly_processed_jobs"] = processed_now
        summary["newly_processed_pages"] = pages_now
        summary["cross_page_reconciled_pages"] = reconciled
        summary["elapsed_seconds"] = round(elapsed, 2)

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        report_path = REPORTS_DIR / "quality_triage_summary.json"
        atomic_json(report_path, summary, fsync=False)
        print("\n===== QUALITY PIPELINE SUMMARY =====")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"Checkpoint: {QUALITY_DB}")
        print(f"Report:     {report_path}")
        print("API requests: 0 | Original Qwen outputs: PRESERVED")
        return summary
    finally:
        qconn.close()


def cli():
    parser = argparse.ArgumentParser(
        description="Incremental deterministic post-processing & page-level quality triage."
    )
    parser.add_argument("--limit", type=int, default=0, help="Max new jobs to evaluate (0 = all)")
    parser.add_argument("--workers", type=int, default=8, help="Parallel CPU/IO worker threads")
    parser.add_argument("--batch-size", type=int, default=500, help="SQLite commit batch size")
    parser.add_argument("--no-write-candidates", action="store_true", help="Skip writing candidate JSON files")
    parser.add_argument("--no-reconcile", action="store_true", help="Skip cross-page reconciliation pass")
    parser.add_argument("--reprocess-all", action="store_true", help="Re-evaluate all completed jobs with updated validators")
    parser.add_argument("--watch", action="store_true", help="Run continuously, incrementally auditing newly completed jobs")
    parser.add_argument("--poll-interval", type=int, default=60, help="Seconds between incremental watch passes")
    parser.add_argument("--frozen-checkpoint", type=Path, help="Limit quality catch-up to frozen milestone jobs")
    args = parser.parse_args()
    frozen_jobs = None
    if args.frozen_checkpoint:
        with connect_ro(args.frozen_checkpoint) as snapshot:
            frozen_jobs = {job for job, in snapshot.execute("SELECT DISTINCT job_id FROM snapshot_pages")}
        if not frozen_jobs:
            parser.error("The frozen checkpoint contains no jobs")

    with exclusive_lock(QUALITY_LOCK):
        if args.watch:
            print(f"[quality_processor] Continuous incremental watch mode started (poll={args.poll_interval}s, workers={args.workers})", flush=True)
            first = True
            while True:
                try:
                    run_incremental_quality_pass(
                        limit=args.limit,
                        workers=args.workers,
                        batch_size=args.batch_size,
                        write_candidates=not args.no_write_candidates,
                        reconcile_cross_page=not args.no_reconcile,
                        reprocess_all=args.reprocess_all if first else False,
                        frozen_jobs=frozen_jobs,
                    )
                    first = False
                except Exception as exc:
                    print(f"[quality_processor] Watch pass error: {type(exc).__name__}: {exc}", flush=True)
                time.sleep(max(10, args.poll_interval))
        else:
            run_incremental_quality_pass(
                limit=args.limit,
                workers=args.workers,
                batch_size=args.batch_size,
                write_candidates=not args.no_write_candidates,
                reconcile_cross_page=not args.no_reconcile,
                reprocess_all=args.reprocess_all,
                frozen_jobs=frozen_jobs,
            )


if __name__ == "__main__":
    cli()
