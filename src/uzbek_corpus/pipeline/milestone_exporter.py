"""Automatic 1,000,000-Page Milestone CPT Dataset Export Pipeline.

Non-intrusive, persistent, incremental, streaming, crash-safe exporter that:
  1. Monitors unique corrected physical PDF pages read-only against
     `qwen_production_v7_4pages.sqlite` without stopping or locking production.
  2. Triggers ONCE when unique corrected pages reach `MILESTONE_TARGET_PAGES` (1,000,000).
  3. Freezes an immutable snapshot in `milestone_1m/export_checkpoint.sqlite`,
     preserving exact document/page provenance, inference model attribution
     (historical Qwen vs ZehnMind-26B V4.1), and document boundary completeness.
  4. Runs deterministic quality processing (reusing `quality_pipeline_v1.sqlite`
     and `candidate_decisions` / `column_recovery_results`, zero LLM API calls).
  5. Reconstructs natural document hierarchy (PDF outline + heading/chapter structure)
     and cross-page sentence/paragraph/table/formula continuity without bridging
     missing, unprocessed, or unresolved pages (deferring incomplete boundary
     sections into `deferred_sections.jsonl` and critical failures into
     `quarantine_manifest.jsonl`).
  6. Streams clean UTF-8 NFC `{"text":"..."}` records (ONE LOGICAL SECTION = ONE
     JSONL ROW) into `milestone_1m/uzbek_corpus_1m.jsonl` with bounded RAM,
     separate `provenance_manifest.jsonl`, exact tokenizer-based token counts,
     comprehensive statistics/quality/integrity reports, and `SHA256SUMS`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from uzbek_corpus.config import (
    ALLOWED_MODEL,
    DB,
    DEFAULT_LOCAL_TOKENIZER_CANDIDATES,
    MILESTONE_1M_DIR,
    MILESTONE_1M_LOCK,
    MILESTONE_TARGET_PAGES,
    MIN_FREE_DISK_BYTES,
    QUALITY_DB,
    ROOT,
)
from uzbek_corpus.db import exclusive_lock
from uzbek_corpus.pipeline.milestone_source import heading_evidence, nearby_table_titles, recover_native_gaps, repair_vector_table_breaks, source_key
from uzbek_corpus.pipeline.milestone_staging import (
    attach_frozen_membership, copy_frozen_membership, prepare_streams, reconcile_staging, sync_streams,
)
from uzbek_corpus.validators.chemical_validator import evaluate_chemical_integrity
from uzbek_corpus.validators.engineering_validator import evaluate_engineering_integrity
from uzbek_corpus.validators.scientific_validator import evaluate_scientific_integrity
from uzbek_corpus.pipeline.dataset_builder import (
    HARD_CORRUPTION_FLAGS,
    _load_best_candidates,
    _merge_paragraph_texts,
    _should_merge_cross_page,
)
from uzbek_corpus.storage import atomic_json, load_ocr
from uzbek_corpus.validators.block_classifier import (
    SECTION_BOUNDARY_CLASSES,
    classify_page_blocks,
)
from uzbek_corpus.validators.quality_gate import evaluate_page_quality
from uzbek_corpus.validators.table_validator import validate_table
from uzbek_corpus.validators.text_normalizer import (
    detect_corruption,
    detect_repeated_running_headers,
    is_watermark_text,
    inspect_unicode_encoding,
    normalize_uzbek_apostrophes,
    normalize_text,
    strip_watermark_lines,
    validate_latex_formulas,
)

K14_EVAL_RESULTS_PATH = Path(
    "/home/intern/OCR_between_textbased_and_imagebased/benchmarks/k14_zehnmind_v41_results.json"
)

INTERNAL_LABEL_RE = re.compile(
    r"^\s*\[(?:PARAGRAPH|FORMULA|TABLE|FOOTNOTE|HEADING|CAPTION|LIST|POETRY)\]\s*",
    re.IGNORECASE,
)
INTERNAL_LINE_RE = re.compile(
    r"^\s*(?:\[(?:PARAGRAPH|FORMULA|TABLE|FOOTNOTE|HEADING|CAPTION|LIST|POETRY|PAGE\s+\d+)\]"
    r"|---\s*PAGE\s+\d+\s*---)", re.I | re.M,
)
CHAPTER_RE = re.compile(
    r"^(?:(?:[IVXLCDM]+|\d+)\s*[-–.]?\s*(?:BOB|БОБ|BOʻLIM|БЎЛИМ|QISM|ҚИСМ|CHAPTER|PART)\b|"
    r"(?:BOB|БОБ|BOʻLIM|БЎЛИМ|QISM|ҚИСМ|CHAPTER|PART)\s+(?:[IVXLCDM]+|\d+)\b|"
    r"(?:KIRISH|КИРИШ|XULOSA|ХУЛОСА|MUNDARIJA|МУНДАРИЖА|SOʻZBOSHI|СЎЗБОШИ|ILOVA|ИЛОВА)\b)",
    re.IGNORECASE,
)
SECTION_NUM_RE = re.compile(r"^(?:§\s*\d+|\d+\.\d+(?:\.\d+)*\.?\s+\S)")
DISPLAY_MATH_RE = re.compile(r"\$\$.+?\$\$", re.DOTALL)
INLINE_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)")
TABLE_BLOCK_RE = re.compile(r"(?:^|\n)\s*\|.+\|\s*\n\s*\|[\s|:\-]+\|", re.MULTILINE)
FOOTNOTE_RE = re.compile(r"(?:^|\n)\s*(?:\[\d+\]|\d+\)\s+|\*\s+)")
LITERAL_NEWLINE_RE = re.compile(r"\\n(?![a-zA-Z])")
DEGEN_LOOP_RE = re.compile(r"(.{1,8})\1{9,}")

MILESTONE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS milestone_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS snapshot_docs (
    document_sha256 TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    pdf_path TEXT NOT NULL,
    total_doc_jobs INTEGER NOT NULL,
    snapshot_doc_jobs INTEGER NOT NULL,
    total_doc_pages INTEGER NOT NULL,
    snapshot_doc_pages INTEGER NOT NULL,
    doc_complete_in_snapshot INTEGER NOT NULL,
    export_status TEXT NOT NULL DEFAULT 'pending',
    accepted_sections INTEGER NOT NULL DEFAULT 0,
    deferred_sections INTEGER NOT NULL DEFAULT 0,
    quarantined_sections INTEGER NOT NULL DEFAULT 0,
    validated_pages INTEGER NOT NULL DEFAULT 0,
    exported_pages INTEGER NOT NULL DEFAULT 0,
    deferred_pages INTEGER NOT NULL DEFAULT 0,
    quarantined_pages INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS snapshot_pages (
    document_sha256 TEXT NOT NULL,
    page INTEGER NOT NULL,
    job_id TEXT NOT NULL,
    source TEXT NOT NULL,
    pdf_path TEXT NOT NULL,
    ocr_json_path TEXT NOT NULL,
    output_path TEXT NOT NULL,
    correction_status TEXT NOT NULL,
    inference_model TEXT,
    quality_status TEXT,
    candidate_ref TEXT,
    content_sha256 TEXT,
    PRIMARY KEY (document_sha256, page)
);

CREATE INDEX IF NOT EXISTS idx_sp_doc ON snapshot_pages(document_sha256);
CREATE INDEX IF NOT EXISTS idx_sd_status ON snapshot_docs(export_status);

CREATE TABLE IF NOT EXISTS exported_section_hashes (
    text_sha256 TEXT PRIMARY KEY,
    row_id TEXT NOT NULL,
    row_index INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_esh_row_id ON exported_section_hashes(row_id);

CREATE TABLE IF NOT EXISTS exported_pages_registry (
    document_sha256 TEXT NOT NULL,
    page INTEGER NOT NULL,
    coverage_status TEXT NOT NULL,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (document_sha256, page)
);
"""


def load_previously_exported_sections(
    checkpoint_db: Path | None = None,
) -> tuple[set[str], set[str]]:
    """Load previously exported `(text_sha256_set, row_id_set)` from the milestone
    checkpoint so subsequent incremental exports NEVER duplicate exported sections."""
    db_p = checkpoint_db or (MILESTONE_1M_DIR / "export_checkpoint.sqlite")
    if not db_p.is_file():
        return set(), set()
    try:
        with sqlite3.connect(f"file:{db_p}?mode=ro", uri=True, timeout=10) as conn:
            conn.execute("PRAGMA query_only=ON")
            rows = conn.execute(
                "SELECT text_sha256, row_id FROM exported_section_hashes"
            ).fetchall()
            return {r[0] for r in rows}, {r[1] for r in rows}
    except sqlite3.Error:
        return set(), set()


def init_milestone_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path.resolve().as_uri(), uri=True, timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.executescript(MILESTONE_SCHEMA_SQL)
    conn.commit()
    return conn


def set_state(conn: sqlite3.Connection, **pairs: Any) -> None:
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    pairs["updated_at_utc"] = now_iso
    conn.executemany(
        "INSERT OR REPLACE INTO milestone_state (key, value) VALUES (?, ?)",
        [(k, json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)) for k, v in pairs.items()],
    )
    conn.commit()


def get_state(conn: sqlite3.Connection) -> dict[str, str]:
    try:
        return dict(conn.execute("SELECT key, value FROM milestone_state").fetchall())
    except sqlite3.Error:
        return {}


def count_unique_corrected_pages_fast(main_db: Path = DB) -> dict[str, int]:
    """Fast read-only DB check of uniquely corrected jobs/pages (no directory scanning)."""
    with sqlite3.connect(f"file:{main_db}?mode=ro", uri=True, timeout=15) as conn:
        conn.execute("PRAGMA query_only=ON")
        row = conn.execute("""
            SELECT
                COUNT(*),
                COALESCE(SUM(page_count), 0)
            FROM correction_jobs
            WHERE status IN ('processed', 'needs_recovery', 'validated')
              AND output_path IS NOT NULL
              AND output_path != ''
              AND (error IS NULL OR error = '')
        """).fetchone()
        return {"corrected_jobs": int(row[0] or 0), "corrected_pages": int(row[1] or 0)}


def resolve_local_tokenizer(tokenizer_name_or_path: str | None = None) -> tuple[Any | None, str | None]:
    """Load an exact local CPT tokenizer without making network downloads."""
    tok, label, _rev = resolve_local_tokenizer_with_revision(tokenizer_name_or_path)
    return tok, label


def resolve_local_tokenizer_with_revision(
    tokenizer_name_or_path: str | None = None,
) -> tuple[Any | None, str | None, str | None]:
    """Load an exact local CPT tokenizer along with its immutable snapshot revision."""
    candidates = [tokenizer_name_or_path] if tokenizer_name_or_path else list(DEFAULT_LOCAL_TOKENIZER_CANDIDATES)
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None, None, None

    for cand in candidates:
        if not cand:
            continue
        p = Path(cand)
        load_target = str(p)
        revision = None
        if p.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", p.name):
            revision = p.name
        if p.is_dir() and (p / "snapshots").is_dir():
            snaps = sorted((p / "snapshots").iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
            if snaps:
                load_target = str(snaps[0])
                revision = snaps[0].name
        if not Path(load_target).exists() and tokenizer_name_or_path is None:
            continue
        try:
            tok = AutoTokenizer.from_pretrained(load_target, local_files_only=True, trust_remote_code=False)
            return tok, p.parent.parent.name if p.parent.name == "snapshots" else p.name, revision
        except Exception:
            continue
    return None, None, None


def _extract_pdf_outline(pdf_path: str) -> dict[int, list[tuple[int, str]]]:
    """Read-only PDF outline/TOC lookup mapping 1-based page -> [(level, title)]."""
    if not pdf_path or not Path(pdf_path).is_file():
        return {}
    try:
        import pymupdf

        doc = pymupdf.open(pdf_path)
        try:
            toc = doc.get_toc(simple=True) or []
        finally:
            doc.close()
        by_page: dict[int, list[tuple[int, str]]] = defaultdict(list)
        for level, title, page_num in toc:
            if page_num and title and title.strip():
                by_page[int(page_num)].append((int(level), unicodedata.normalize("NFC", title.strip())))
        return dict(by_page)
    except Exception:
        return {}


_UZ_LAT_LANG_RE = re.compile(
    r"(?:[OoGg]\u02bb|\u02bc|\b(?:va|bilan|uchun|bo\u02bbl\w*|o\u02bbzbek\w*|hamda|ham|edi|ekan|kerak|mumkin|"
    r"orqali|asosida|qilish|etish|tizimi|sohasi|haqida|bo\u02bbyicha|quyidagi|natijada|shuningdek|barcha|boshqa)\b)",
    re.IGNORECASE,
)
_UZ_CYR_LANG_RE = re.compile(
    r"[ўқғҳЎҚҒҲ]|\b(?:ва|билан|учун|эди|экан|ҳам|ҳамда|бўлиб|бўлган|қилиш|маъно\w*|керак|мумкин|"
    r"орқали|асосида|тизим\w*|соҳа\w*|ҳақида|бўйича|қуйидаги|барча|бошқа|мени|сени|улар|шунингдек)\b",
    re.IGNORECASE,
)
_RU_LANG_RE = re.compile(
    r"\b(?:что|как|для|или|при|под|над|без|про|через|между|после|перед|этого|этой|этом|"
    r"было|были|быть|может|также|более|только|своей|своих|которые|который|которая|является|"
    r"году|года|века|области|страны|однако|поэтому|если|когда|всех|среди|между)\b",
    re.IGNORECASE,
)
_EN_LANG_RE = re.compile(
    r"\b(?:the|and|for|with|that|this|from|which|have|were|been|into|their|about|would|could|should|"
    r"between|through|under|above|after|before|during|however|therefore|because|these|those)\b",
    re.IGNORECASE,
)


def classify_section_language(text: str, *, is_dictionary: bool = False) -> dict[str, Any]:
    """Identify section language (`uzbek_latin`, `uzbek_cyrillic`, `uzbek_mixed`,
    `bilingual_*`, or `foreign_*`) so entirely foreign sections are separated cleanly
    while bilingual dictionaries and Uzbek educational texts are preserved."""
    scripts = _detect_script_char_counts(text)
    uz_lat_hits = len(_UZ_LAT_LANG_RE.findall(text))
    uz_cyr_hits = len(_UZ_CYR_LANG_RE.findall(text))
    uz_cyr_special = len(re.findall(r"[ўқғҳЎҚҒҲ]", text))
    ru_hits = len(_RU_LANG_RE.findall(text))
    en_hits = len(_EN_LANG_RE.findall(text))
    ar_chars = scripts["arabic"]
    non_ws_len = max(1, sum(scripts.values()))

    has_uz_lat = uz_lat_hits >= 2 or (uz_lat_hits >= 1 and scripts["uzbek_latin"] >= 20)
    has_uz_cyr = uz_cyr_special >= 1 or uz_cyr_hits >= 2 or (uz_cyr_hits >= 1 and scripts["uzbek_cyrillic"] >= 20)

    if is_dictionary and (has_uz_lat or has_uz_cyr or uz_lat_hits >= 1 or uz_cyr_hits >= 1):
        if ru_hits >= 1 or scripts["uzbek_cyrillic"] >= 15:
            lang = "bilingual_uzbek_russian"
        elif en_hits >= 1 or scripts["uzbek_latin"] >= 15:
            lang = "bilingual_uzbek_english"
        elif ar_chars >= 6:
            lang = "bilingual_uzbek_arabic"
        else:
            lang = "uzbek_cyrillic" if scripts["uzbek_cyrillic"] > scripts["uzbek_latin"] else "uzbek_latin"
        return {"language": lang, "is_foreign": False, "is_bilingual": lang.startswith("bilingual_"), "scripts": scripts}

    if has_uz_lat or has_uz_cyr:
        if ru_hits >= 8 and ru_hits >= uz_cyr_hits:
            lang = "bilingual_uzbek_russian"
        elif en_hits >= 8 and en_hits >= uz_lat_hits:
            lang = "bilingual_uzbek_english"
        elif ar_chars >= 40 and (ar_chars / non_ws_len) >= 0.12:
            lang = "bilingual_uzbek_arabic"
        elif has_uz_lat and has_uz_cyr:
            lang = "uzbek_mixed"
        elif has_uz_cyr:
            lang = "uzbek_cyrillic"
        else:
            lang = "uzbek_latin"
        return {"language": lang, "is_foreign": False, "is_bilingual": lang.startswith("bilingual_"), "scripts": scripts}

    # Check if this is predominantly non-Uzbek foreign text (with enough signal to avoid dropping short math/tables)
    if non_ws_len >= 120:
        if ru_hits >= 5 and uz_cyr_special == 0 and uz_cyr_hits == 0:
            return {"language": "foreign_russian", "is_foreign": True, "is_bilingual": False, "scripts": scripts}
        if en_hits >= 5 and uz_lat_hits == 0:
            return {"language": "foreign_english", "is_foreign": True, "is_bilingual": False, "scripts": scripts}
        if ar_chars / non_ws_len >= 0.65 and uz_lat_hits == 0 and uz_cyr_hits == 0:
            return {"language": "foreign_arabic", "is_foreign": True, "is_bilingual": False, "scripts": scripts}

    lang = "uzbek_cyrillic" if scripts["uzbek_cyrillic"] > scripts["uzbek_latin"] else "uzbek_latin"
    return {"language": lang, "is_foreign": False, "is_bilingual": False, "scripts": scripts}


def _detect_script_char_counts(text: str) -> dict[str, int]:
    lat = cyr = ara = other = 0
    for ch in text:
        if ch.isspace():
            continue
        cp = ord(ch)
        if (0x0041 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F) or cp in (0x02BB, 0x02BC):
            lat += 1
        elif 0x0400 <= cp <= 0x052F:
            cyr += 1
        elif (0x0600 <= cp <= 0x06FF) or (0x0750 <= cp <= 0x077F) or (0xFB50 <= cp <= 0xFDFF) or (0xFE70 <= cp <= 0xFEFF):
            ara += 1
        else:
            other += 1
    return {
        "uzbek_latin": lat,
        "uzbek_cyrillic": cyr,
        "arabic": ara,
        "other": other,
    }


def _strip_internal_labels(text: str) -> str:
    lines = [INTERNAL_LABEL_RE.sub("", ln) for ln in text.splitlines()]
    return "\n".join(lines).strip()


def _count_structural_elements(text: str, blocks: list[dict[str, Any]]) -> dict[str, int]:
    paragraphs = sum(1 for b in blocks if b["type"] in {"paragraph", "list", "poetry", "caption"})
    formulas = sum(1 for b in blocks if b["type"] == "formula")
    if formulas == 0:
        formulas = len(DISPLAY_MATH_RE.findall(text)) + len(INLINE_MATH_RE.findall(text))
    tables = sum(1 for b in blocks if b["type"] == "table")
    if tables == 0:
        tables = len(TABLE_BLOCK_RE.findall(text))
    footnotes = sum(1 for b in blocks if b["type"] == "footnote")
    if footnotes == 0:
        footnotes = len(FOOTNOTE_RE.findall(text))
    return {
        "paragraphs": max(paragraphs, 1 if text.strip() else 0),
        "formulas": formulas,
        "tables": tables,
        "footnotes": footnotes,
    }


def freeze_milestone_snapshot(
    mconn: sqlite3.Connection,
    main_db: Path = DB,
    milestone_target: int = MILESTONE_TARGET_PAGES,
    max_docs: int = 0,
    force_below_milestone: bool = False,
) -> dict[str, Any]:
    """Create a consistent, immutable page & document inventory in export_checkpoint.sqlite."""
    st = get_state(mconn)
    if st.get("snapshot_status") == "FROZEN":
        return {
            "already_frozen": True,
            "snapshot_unique_pages": int(st.get("snapshot_corrected_pages", 0)),
            "snapshot_documents": int(st.get("snapshot_documents", 0)),
        }

    set_state(
        mconn,
        milestone_target_pages=milestone_target,
        snapshot_status="FREEZING",
        export_status="IN_PROGRESS",
        milestone_triggered_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )

    with sqlite3.connect(f"file:{main_db}?mode=ro", uri=True, timeout=60) as rconn:
        rconn.execute("PRAGMA query_only=ON")

        # Single-pass zero-sort scan over correction_jobs (avoids slow SQLite temp-B-tree sorts on USB SSD)
        doc_totals_jobs: Counter[str] = Counter()
        doc_totals_pages: Counter[str] = Counter()
        seen_pages: set[tuple[str, int]] = set()
        doc_meta: dict[str, dict[str, Any]] = {}
        doc_snap_jobs: Counter[str] = Counter()
        doc_snap_pages: Counter[str] = Counter()
        selected_docs: set[str] = set()
        page_batch: list[tuple[Any, ...]] = []
        eligible_statuses = {"processed", "needs_recovery", "validated"}

        cur = rconn.execute("""
            SELECT job_id, document_sha256, source, pdf_path, ocr_json_path,
                   page_ids, page_count, status, output_path, error
            FROM correction_jobs
        """)

        for job_id, sha, source, pdf_path, ocr_path, page_ids_json, pcnt, status, out_path, err in cur:
            doc_totals_jobs[sha] += 1
            doc_totals_pages[sha] += int(pcnt or 0)

            if status not in eligible_statuses or not out_path or (err is not None and err != ""):
                continue

            if max_docs > 0 and sha not in selected_docs:
                if len(selected_docs) >= max_docs:
                    continue
                selected_docs.add(sha)

            try:
                pids = json.loads(page_ids_json)
            except ValueError:
                continue

            added_any = False
            for pid in pids:
                pid_int = int(pid)
                key = (sha, pid_int)
                if key in seen_pages:
                    continue
                seen_pages.add(key)
                added_any = True
                doc_snap_pages[sha] += 1
                page_batch.append((
                    sha, pid_int, job_id, source, pdf_path, ocr_path, out_path, status
                ))
            if added_any:
                doc_snap_jobs[sha] += 1
                if sha not in doc_meta:
                    doc_meta[sha] = {"source": source, "pdf_path": pdf_path}

            if len(page_batch) >= 20_000:
                mconn.executemany("""
                    INSERT OR IGNORE INTO snapshot_pages (
                        document_sha256, page, job_id, source, pdf_path,
                        ocr_json_path, output_path, correction_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, page_batch)
                page_batch.clear()

        if page_batch:
            mconn.executemany("""
                INSERT OR IGNORE INTO snapshot_pages (
                    document_sha256, page, job_id, source, pdf_path,
                    ocr_json_path, output_path, correction_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, page_batch)
            page_batch.clear()

        doc_totals = {sha: (doc_totals_jobs[sha], doc_totals_pages[sha]) for sha in doc_meta}

    unique_page_count = len(seen_pages)
    if not force_below_milestone and max_docs == 0 and unique_page_count < milestone_target:
        # Roll back partial snapshot cleanly if true deduplicated count is still below 1M
        mconn.execute("DELETE FROM snapshot_pages")
        mconn.execute("DELETE FROM snapshot_docs")
        set_state(
            mconn,
            snapshot_status="WAITING",
            export_status="WAITING",
            last_checked_unique_pages=unique_page_count,
        )
        return {
            "already_frozen": False,
            "below_milestone": True,
            "snapshot_unique_pages": unique_page_count,
        }

    doc_rows = []
    for sha, meta in doc_meta.items():
        tot_j, tot_p = doc_totals.get(sha, (doc_snap_jobs[sha], doc_snap_pages[sha]))
        complete = 1 if (doc_snap_jobs[sha] >= tot_j and doc_snap_pages[sha] >= tot_p) else 0
        doc_rows.append((
            sha, meta["source"], meta["pdf_path"],
            tot_j, doc_snap_jobs[sha], tot_p, doc_snap_pages[sha], complete,
        ))
    mconn.executemany("""
        INSERT OR IGNORE INTO snapshot_docs (
            document_sha256, source, pdf_path,
            total_doc_jobs, snapshot_doc_jobs, total_doc_pages, snapshot_doc_pages,
            doc_complete_in_snapshot
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, doc_rows)
    mconn.commit()

    set_state(
        mconn,
        snapshot_status="FROZEN",
        quality_audit_status="IN_PROGRESS",
        section_assembly_status="PENDING",
        export_status="IN_PROGRESS",
        snapshot_corrected_pages=unique_page_count,
        snapshot_documents=len(doc_rows),
        snapshot_complete_documents=sum(r[7] for r in doc_rows),
        snapshot_partial_documents=sum(1 - r[7] for r in doc_rows),
    )
    return {
        "already_frozen": False,
        "below_milestone": False,
        "snapshot_unique_pages": unique_page_count,
        "snapshot_documents": len(doc_rows),
    }


def _load_doc_quality_rows(qconn: sqlite3.Connection | None, sha: str) -> dict[tuple[str, int], dict[str, Any]]:
    if qconn is None:
        return {}
    out: dict[tuple[str, int], dict[str, Any]] = {}
    try:
        rows = qconn.execute("""
            SELECT job_id, page, route, candidate_status, source_verified,
                   candidate_path, remaining_reasons_json, content_sha256, content_type
            FROM page_quality
            WHERE document_sha256 = ?
        """, (sha,)).fetchall()
    except sqlite3.OperationalError:
        rows = qconn.execute("""
            SELECT job_id, page, route, candidate_status, source_verified,
                   candidate_path, remaining_reasons_json, content_sha256
            FROM page_quality
            WHERE document_sha256 = ?
        """, (sha,)).fetchall()
    for row in rows:
        out[(row[0], int(row[1]))] = {
            "route": row[2],
            "candidate_status": row[3],
            "source_verified": bool(row[4]),
            "candidate_path": row[5],
            "remaining_reasons": json.loads(row[6]) if row[6] else [],
            "content_sha256": row[7],
            "content_type": row[8] if len(row) > 8 else None,
        }
    return out


def _load_lineage_and_ts_maps(
    main_db: Path = DB,
) -> tuple[dict[tuple[str, int], tuple[str, str]], dict[str, str]]:
    """Load read-only per-page primary model provenance from dataset_registry.sqlite
    and job updated_at timestamps from main_db so historical Qwen4-35B vs ZehnMind V4.1
    attribution is exact (never UNKNOWN when verified)."""
    lineage_map: dict[tuple[str, int], tuple[str, str]] = {}
    reg_db = ROOT / "version_registry" / "dataset_registry.sqlite"
    if reg_db.is_file():
        try:
            with sqlite3.connect(f"file:{reg_db}?mode=ro", uri=True, timeout=30) as vconn:
                vconn.execute("PRAGMA query_only=ON")
                for jid, pg, pmid, confidence in vconn.execute(
                    "SELECT primary_job_id, physical_page, primary_model_id, primary_provenance_status FROM page_lineage "
                    "WHERE primary_model_id IS NOT NULL AND primary_model_id NOT IN ('UNKNOWN', 'PRE_FLAGGED_NONE')"
                ):
                    lineage_map[(jid, int(pg))] = (pmid, confidence)
        except sqlite3.Error:
            pass

    job_ts_map: dict[str, str] = {}
    if main_db.is_file():
        try:
            with sqlite3.connect(f"file:{main_db}?mode=ro", uri=True, timeout=30) as mconn:
                mconn.execute("PRAGMA query_only=ON")
                for jid, upd in mconn.execute(
                    "SELECT job_id, updated_at FROM correction_jobs "
                    "WHERE status IN ('processed','needs_recovery','validated') AND output_path IS NOT NULL"
                ):
                    if upd:
                        job_ts_map[jid] = str(upd)
        except sqlite3.Error:
            pass
    return lineage_map, job_ts_map


def _resolve_doc_pages(
    sha: str,
    snap_pages: list[dict[str, Any]],
    best_candidates: dict[tuple[str, int], dict[str, Any]],
    qconn: sqlite3.Connection | None,
    *,
    lineage_map: dict[tuple[str, int], tuple[str, str]] | None = None,
    job_ts_map: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[int, str], list[dict[str, Any]], Counter]:
    """Resolve every snapshot page for one document using best candidate -> quality_v2 -> inline deterministic gate.

    Zero LLM API calls. Returns:
      (approved_pages_ordered, skipped_page_reasons_by_pid, quarantined_page_records, page_stats)
    """
    q_map = _load_doc_quality_rows(qconn, sha)
    page_stats = Counter()
    approved_pages: list[dict[str, Any]] = []
    skipped_reasons: dict[int, str] = {}
    quarantined_pages: list[dict[str, Any]] = []
    dict_page_count = sum(1 for v in q_map.values() if v.get("content_type") == "dictionary")
    if q_map and dict_page_count >= max(2, int(len(q_map) * 0.3)):
        page_stats["is_dictionary_doc"] = 1

    # Cache loaded JSON files per job within this single document (bounded RAM)
    job_result_cache: dict[str, dict[str, Any] | None] = {}
    ocr_cache: dict[str, dict[int, dict[str, Any]]] = {}

    def _get_job_json(path_str: str) -> dict[str, Any] | None:
        if path_str not in job_result_cache:
            p = Path(path_str)
            if p.is_file():
                try:
                    job_result_cache[path_str] = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    job_result_cache[path_str] = None
            else:
                job_result_cache[path_str] = None
        return job_result_cache[path_str]

    def _get_ocr(ocr_path: str) -> dict[int, dict[str, Any]]:
        if ocr_path not in ocr_cache:
            try:
                ocr_cache[ocr_path] = load_ocr(ocr_path) if ocr_path and Path(ocr_path).is_file() else {}
            except Exception:
                ocr_cache[ocr_path] = {}
        return ocr_cache[ocr_path]

    for sp in sorted(snap_pages, key=lambda r: r["page"]):
        pid = int(sp["page"])
        job_id = sp["job_id"]
        key = (job_id, pid)
        out_path = sp["output_path"]
        page_stats["snapshot_pages"] += 1

        jdata = _get_job_json(out_path)
        inferred_model = (
            (jdata.get("inference_model_id") or jdata.get("served_model_id") or jdata.get("model"))
            if isinstance(jdata, dict)
            else None
        )
        confidence = "RESULT_ARTIFACT_MODEL" if inferred_model else "UNKNOWN"
        if not inferred_model and lineage_map and key in lineage_map:
            inferred_model, confidence = lineage_map[key]
        if not inferred_model and job_ts_map is not None:
            upd = job_ts_map.get(job_id, "")
            if upd and upd <= "2026-12-21 05:10:00":
                inferred_model = "qwen4-35b"
            elif upd and upd >= "2026-12-21 09:24:15":
                inferred_model = "zehnmind-26b-v41"
            if inferred_model:
                confidence = "TIMELINE_INFERRED"
        inferred_model = inferred_model or "UNKNOWN"

        # 1. Accepted recovery candidate (Vision / Agreement / Text)
        qinfo = q_map.get(key)
        cand = best_candidates.get(key)
        if qinfo and qinfo["source_verified"] and qinfo["candidate_path"]:
            cand = None
        if cand:
            cdata = _get_job_json(cand["path"])
            pg_obj = None
            if isinstance(cdata, dict):
                if isinstance(cdata.get("pages"), dict) and str(pid) in cdata["pages"]:
                    pg_obj = cdata["pages"][str(pid)].get("page")
                else:
                    pg_obj = next(
                        (p for p in (cdata.get("corrected") or {}).get("pages", []) if p.get("page") == pid),
                        None,
                    )
            if pg_obj:
                c_model = (cdata.get("inference_model_id") or cdata.get("model") or inferred_model) if isinstance(cdata, dict) else inferred_model
                page_stats["quality_audited_pages"] += 1
                page_stats["final_approved_pages"] += 1
                approved_pages.append({
                    **pg_obj,
                    "source_tier": f"{cand['engine_version']}:{cand['decision']}",
                    "candidate_ref": cand["path"],
                    "source_verified": bool(cand.get("source_verified")),
                    "inference_model": c_model,
                    "primary_model": inferred_model,
                    "primary_provenance_status": confidence,
                    "unresolved_issues": [],
                })
                continue

        # 2. Existing page_quality record in quality_pipeline_v1.sqlite
        if qinfo is not None:
            page_stats["quality_audited_pages"] += 1
            cstatus = qinfo["candidate_status"]
            if cstatus in {"structurally_valid", "source_verified", "final_approved"}:
                pg_obj = None
                cpath = qinfo.get("candidate_path")
                cand_model = inferred_model
                if cpath:
                    cdata = _get_job_json(cpath)
                    if isinstance(cdata, dict):
                        cand_model = cdata.get("inference_model_id") or cdata.get("served_model_id") or cdata.get("model") or inferred_model
                        if isinstance(cdata.get("page_obj"), dict) and cdata["page_obj"].get("page") == pid:
                            pg_obj = cdata["page_obj"]
                        elif isinstance(cdata.get("pages"), dict) and str(pid) in cdata["pages"]:
                            pg_obj = cdata["pages"][str(pid)].get("page")
                        else:
                            pg_obj = next(
                                (p for p in (cdata.get("corrected") or {}).get("pages", []) if p.get("page") == pid),
                                None,
                            )
                if pg_obj is None and isinstance(jdata, dict):
                    pg_obj = next(
                        (p for p in (jdata.get("corrected") or {}).get("pages", []) if p.get("page") == pid),
                        None,
                    )
                if pg_obj:
                    page_stats["final_approved_pages"] += 1
                    approved_pages.append({
                        **pg_obj,
                        "source_tier": f"quality_v2:{cstatus}",
                        "candidate_ref": cpath or out_path,
                        "source_verified": bool(qinfo["source_verified"]),
                        "inference_model": cand_model,
                        "primary_model": inferred_model,
                        "primary_provenance_status": confidence,
                        "unresolved_issues": qinfo["remaining_reasons"],
                    })
                    continue
            elif cstatus == "quarantined":
                page_stats["quarantined_pages"] += 1
                skipped_reasons[pid] = "quarantined"
                quarantined_pages.append({
                    "document_sha256": sha,
                    "source": sp["source"],
                    "pdf_path": sp["pdf_path"],
                    "job_id": job_id,
                    "page": pid,
                    "inference_model": inferred_model,
                    "reason": "QUALITY_GATE_QUARANTINE",
                    "remaining_reasons": qinfo["remaining_reasons"],
                })
                continue
            else:
                page_stats["deferred_unresolved_pages"] += 1
                skipped_reasons[pid] = f"unresolved:{qinfo['route']}"
                continue

        # 3. Job not yet in quality_pipeline_v1.sqlite -> run deterministic evaluate_page_quality inline (0 API calls!)
        if not isinstance(jdata, dict):
            page_stats["quarantined_pages"] += 1
            skipped_reasons[pid] = "missing_correction_json"
            quarantined_pages.append({
                "document_sha256": sha,
                "source": sp["source"],
                "pdf_path": sp["pdf_path"],
                "job_id": job_id,
                "page": pid,
                "inference_model": inferred_model,
                "primary_model": inferred_model,
                "primary_provenance_status": confidence,
                "reason": "MISSING_CORRECTION_OUTPUT",
                "remaining_reasons": ["MISSING_CORRECTION_OUTPUT"],
            })
            continue

        corrected = jdata.get("corrected") or {}
        pg_raw = next((p for p in corrected.get("pages", []) if p.get("page") == pid), None)
        if pg_raw is None:
            page_stats["quarantined_pages"] += 1
            skipped_reasons[pid] = "missing_page_in_output"
            quarantined_pages.append({
                "document_sha256": sha,
                "source": sp["source"],
                "pdf_path": sp["pdf_path"],
                "job_id": job_id,
                "page": pid,
                "inference_model": inferred_model,
                "reason": "MISSING_PAGE_IN_OUTPUT",
                "remaining_reasons": ["MISSING_PAGE_IN_OUTPUT"],
            })
            continue

        page_flags = [
            f for f in (jdata.get("flags") or [])
            if f.get("page") == pid
        ]
        ocr_pages = _get_ocr(sp["ocr_json_path"])
        ocr_page = ocr_pages.get(pid)
        ocr_neighbors = [ocr_pages[i] for i in range(pid - 2, pid + 3) if i in ocr_pages and i != pid]

        ev = evaluate_page_quality(
            pg_raw,
            page_flags,
            ocr_page=ocr_page,
        )
        page_stats["quality_audited_pages"] += 1
        cstatus = ev["candidate_status"]
        if cstatus in {"structurally_valid", "source_verified", "final_approved"}:
            page_stats["final_approved_pages"] += 1
            approved_pages.append({
                **ev["postprocessed_page"],
                "source_tier": f"inline_quality_v2:{cstatus}",
                "candidate_ref": out_path,
                "source_verified": bool(ev.get("source_verified")),
                "inference_model": inferred_model,
                "unresolved_issues": [f["reason"] for f in ev["remaining_flags"]],
            })
        elif cstatus == "quarantined":
            page_stats["quarantined_pages"] += 1
            skipped_reasons[pid] = "quarantined"
            quarantined_pages.append({
                "document_sha256": sha,
                "source": sp["source"],
                "pdf_path": sp["pdf_path"],
                "job_id": job_id,
                "page": pid,
                "inference_model": inferred_model,
                "reason": "INLINE_QUALITY_GATE_QUARANTINE",
                "remaining_reasons": sorted({f["reason"] for f in ev["remaining_flags"]}),
            })
        else:
            page_stats["deferred_unresolved_pages"] += 1
            skipped_reasons[pid] = f"unresolved:{ev['route']}"

    return approved_pages, skipped_reasons, quarantined_pages, page_stats


def unicode_section_issues(text, audit):
    encoding = inspect_unicode_encoding(text)
    errors = []
    if any(encoding[key] for key in (
        "has_fffd", "has_control", "has_mojibake", "symbol_pua_count",
        "tall_math_pua_count", "unknown_pua_count",
    )):
        errors.append("CRITICAL_UNICODE")
    if audit["ambiguous_uzbek_apostrophes"]:
        errors.append("UNRESOLVED_UZBEK_APOSTROPHE")
    return errors


def assemble_milestone_document(
    doc_meta: dict[str, Any],
    ordered_pages: list[dict[str, Any]],
    *,
    doc_complete_in_snapshot: bool,
    all_snapshot_page_nums: set[int],
    skipped_page_reasons: dict[int, str],
    use_pdf_outline: bool = True,
    is_dictionary_doc: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], Counter]:
    """Reconstruct natural logical sections with hierarchy, cross-page continuity,
    dictionary entry assembly, language classification, and strict boundary deferral.

    Returns (accepted_sections, deferred_sections, quarantined_sections, doc_stats).
    """
    doc_stats = Counter()
    outline_by_page = _extract_pdf_outline(doc_meta["pdf_path"]) if use_pdf_outline else {}
    max_snap_page = max(all_snapshot_page_nums) if all_snapshot_page_nums else 0
    ordered_pages = sorted(ordered_pages, key=lambda page: page["page"])
    if use_pdf_outline:
        ordered_pages, unresolved_table_pages = repair_vector_table_breaks(doc_meta["pdf_path"], ordered_pages)
        source_headings, source_toc = heading_evidence(doc_meta["pdf_path"], ordered_pages, outline_by_page)
    else:
        unresolved_table_pages = set()
        source_headings, source_toc = {}, set()

    # Step 1: Deterministic block cleanup, internal-label stripping, watermark stripping, NFC, 18-class roles
    toc_titles = {t for entries in outline_by_page.values() for _, t in entries}
    cleaned_pages: list[dict[str, Any]] = []
    dict_blocks_total = 0
    all_blocks_total = 0
    for pg in ordered_pages:
        new_blocks = []
        for blk in pg.get("blocks", []):
            btype = blk["type"]
            raw_txt = blk["text"]
            if is_watermark_text(raw_txt):
                doc_stats["watermark_blocks_removed"] += 1
                continue
            txt, wm_removed = (raw_txt, []) if btype == "code" else strip_watermark_lines(raw_txt)
            doc_stats["watermark_lines_removed"] += len(wm_removed)
            if btype != "code":
                txt = _strip_internal_labels(txt)
            txt = normalize_text(txt, block_type=btype)
            if btype != "code":
                txt = txt.strip()
            if not txt.strip():
                continue
            new_blocks.append({**blk, "type": btype, "text": txt})

        nearby_table_titles(new_blocks)
        enriched, s_cnts = classify_page_blocks(
            {"blocks": new_blocks},
            page_index=pg["page"] - 1,
            toc_titles=toc_titles,
        )
        boundary_decisions = {decision["heading_key"]: decision for decision in pg.get("verified_section_boundaries", [])
                              if pg.get("source_verified") and decision.get("accepted")}
        for block in enriched:
            key = source_key(block["text"])
            verdict = source_headings.get((pg["page"], key))
            if (verdict == "inline" and block["type"] == "heading"):
                block.update(type="paragraph", structural_role="PARAGRAPH", is_section_boundary=False)
            elif verdict in {"uncertain", None} and key in boundary_decisions and block["type"] in {"heading", "paragraph"}:
                role = boundary_decisions[key]["role"]
                block.update(type="heading", structural_role="CHAPTER_HEADING" if role == "CHAPTER_TITLE" else role,
                             is_section_boundary=True, boundary_provenance=boundary_decisions[key])
            elif (verdict == "heading" and key in source_toc and block["type"] == "paragraph"):
                block.update(type="heading", structural_role="SECTION_HEADING", is_section_boundary=True)
            elif verdict == "uncertain" and block["is_section_boundary"] and block["type"] == "heading":
                block["unverified_boundary"] = True
        enriched = [block for i, block in enumerate(enriched) if not (
            block["structural_role"] == "PAGE_NUMBER" and i in {0, len(enriched) - 1}
        )]
        doc_stats["false_headings_corrected"] += s_cnts["false_headings_corrected"]
        doc_stats["captions_reclassified"] += s_cnts["captions_reclassified"]
        all_blocks_total += len(enriched)
        dict_blocks_total += sum(1 for b in enriched if b.get("structural_role") == "DICTIONARY_ENTRY")

        cleaned_pages.append({
            "page": int(pg["page"]),
            "blocks": enriched,
            "continues_from_previous": bool(pg.get("continues_from_previous", False)),
            "continues_to_next": bool(pg.get("continues_to_next", False)),
            "source_tier": pg.get("source_tier", "unknown"),
            "candidate_ref": pg.get("candidate_ref"),
            "source_verified": bool(pg.get("source_verified", False)),
            "inference_model": pg.get("inference_model", "UNKNOWN"),
            "primary_model": pg.get("primary_model", pg.get("inference_model", "UNKNOWN")),
            "primary_provenance_status": pg.get("primary_provenance_status", "UNKNOWN"),
            "unresolved_issues": list(pg.get("unresolved_issues") or []),
        })

    if not is_dictionary_doc and all_blocks_total >= 8 and dict_blocks_total >= max(4, int(all_blocks_total * 0.25)):
        is_dictionary_doc = True

    # Step 2: Repeated running header removal
    running_headers = detect_repeated_running_headers([p["blocks"] for p in cleaned_pages])
    if running_headers:
        for pg in cleaned_pages:
            blocks = pg["blocks"]
            if blocks and blocks[0]["text"].strip() in running_headers:
                blocks.pop(0)
                doc_stats["running_headers_removed"] += 1
            if blocks and blocks[-1]["text"].strip() in running_headers:
                blocks.pop()
                doc_stats["running_headers_removed"] += 1

    # Step 3: Hierarchy-aware logical section assembly with strict boundary deferral
    raw_sections: list[dict[str, Any]] = []
    page_sources = {p["page"]: {
        "page": p["page"], "candidate_ref": p["candidate_ref"],
        "primary_model": p["primary_model"], "primary_provenance_status": p["primary_provenance_status"],
        "contributing_model": p["inference_model"], "source_tier": p["source_tier"],
    } for p in cleaned_pages}
    current: dict[str, Any] | None = None
    prev_page: dict[str, Any] | None = None
    active_chapter: str | None = None
    active_section: str | None = None

    def _flush(ended_at_gap: bool = False) -> None:
        nonlocal current
        if current and current["blocks"]:
            current["ended_at_gap"] = ended_at_gap
            raw_sections.append(current)
        current = None

    def _new_section(page_num: int, started_after_gap: bool = False, unit_type: str = "logical_section") -> dict[str, Any]:
        return {
            "blocks": [],
            "headings": [],
            "chapter": active_chapter,
            "section": active_section,
            "pages": [],
            "source_tiers": set(),
            "candidate_refs": set(),
            "inference_models": set(),
            "primary_models": set(),
            "all_source_verified": True,
            "unresolved_issues": set(),
            "started_after_gap": started_after_gap,
            "ended_at_gap": False,
            "anchor_page": page_num,
            "unverified_boundary": False,
            "first_page_cont_prev": False,
            "last_page_cont_next": False,
            "unit_type": unit_type,
        }

    for pg in cleaned_pages:
        page_num = pg["page"]
        blocks = pg["blocks"]

        # Update active chapter/section from PDF outline if this page starts a TOC entry
        for lvl, title in outline_by_page.get(page_num, []):
            if lvl <= 1:
                active_chapter = title
                active_section = None
            elif lvl == 2:
                active_section = title

        if not blocks:
            doc_stats["empty_cleaned_pages"] += 1
            _flush(ended_at_gap=True)
            prev_page = None
            continue

        discontinuous = prev_page is not None and page_num != prev_page["page"] + 1
        started_after_missing = (
            discontinuous
            or (prev_page is None and page_num > 1)
        )
        if discontinuous:
            doc_stats["page_discontinuities"] += 1
            _flush(ended_at_gap=True)

        for idx, blk in enumerate(blocks):
            btype = blk["type"]
            btxt = blk["text"]
            srole = blk.get("structural_role", "")
            is_boundary = bool(blk.get("is_section_boundary")) or (srole in SECTION_BOUNDARY_CLASSES)
            if (idx == 0 and is_boundary and current and current["headings"]
                    and source_key(btxt) == source_key(current["headings"][-1])):
                doc_stats["running_headers_removed"] += 1
                continue

            # Dictionary-aware assembly (Section 10): one complete dictionary entry = one logical unit
            if is_dictionary_doc and srole == "DICTIONARY_ENTRY":
                if current and any(b["type"] != "heading" for b in current["blocks"]):
                    _flush(ended_at_gap=False)
                if current is None:
                    current = _new_section(page_num, started_after_gap=False, unit_type="dictionary_entry")
                    current["first_page_cont_prev"] = False
                else:
                    current["unit_type"] = "dictionary_entry"
                current["blocks"].append(dict(blk))
            elif btype == "heading" and is_boundary:
                is_chap = (srole == "CHAPTER_HEADING") or bool(CHAPTER_RE.match(btxt))
                is_sec = (srole in {"SECTION_HEADING", "SUBSECTION_HEADING", "APPENDIX_HEADING", "BIBLIOGRAPHY"}) or bool(SECTION_NUM_RE.match(btxt))
                if current and any(b["type"] != "heading" for b in current["blocks"]):
                    current["unverified_boundary"] |= bool(blk.get("unverified_boundary"))
                    _flush(ended_at_gap=False)
                if is_chap:
                    active_chapter = btxt[:200]
                    active_section = None
                elif is_sec or not active_chapter:
                    active_section = btxt[:200]
                else:
                    active_section = btxt[:200]

                if current is None:
                    current = _new_section(page_num, started_after_gap=False)
                    current["first_page_cont_prev"] = False
                current["chapter"] = active_chapter
                current["section"] = active_section
                current["headings"].append(btxt)
                current["blocks"].append(dict(blk))
                current["unverified_boundary"] |= bool(blk.get("unverified_boundary"))
            else:
                if current is None:
                    current = _new_section(page_num, started_after_gap=started_after_missing)
                    current["first_page_cont_prev"] = pg["continues_from_previous"]
                    started_after_missing = False

                if (
                    idx == 0
                    and prev_page is not None
                    and not discontinuous
                    and current["blocks"]
                    and _should_merge_cross_page(prev_page, pg, current["blocks"][-1], blk)
                ):
                    current["blocks"][-1]["text"] = _merge_paragraph_texts(
                        current["blocks"][-1]["text"], btxt
                    )
                    doc_stats["cross_page_merges"] += 1
                else:
                    current["blocks"].append(dict(blk))

            for covered in range(page_num, blk.get("source_end_page", page_num) + 1):
                if covered not in current["pages"]:
                    current["pages"].append(covered)
            current["last_page_cont_next"] = pg["continues_to_next"]
            current["source_tiers"].add(pg["source_tier"])
            if pg.get("candidate_ref"):
                current["candidate_refs"].add(pg["candidate_ref"])
            current["inference_models"].add(pg["inference_model"])
            current["primary_models"].add(pg["primary_model"])
            if not pg.get("source_verified"):
                current["all_source_verified"] = False
            for ui in pg.get("unresolved_issues") or []:
                current["unresolved_issues"].add(ui)

        prev_page = pg

    _flush(ended_at_gap=not doc_complete_in_snapshot or bool(
        prev_page and prev_page["page"] < max_snap_page
    ))

    # Step 4: Validate & classify each section into ACCEPTED, DEFERRED, or QUARANTINED
    accepted: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    anchors = Counter()

    for sec_idx, sec in enumerate(raw_sections, start=1):
        hard_errors: list[str] = []
        defer_reasons: list[str] = []

        for blk in sec["blocks"]:
            btype = blk["type"]
            txt = blk["text"]

            if DEGEN_LOOP_RE.search(txt):
                hard_errors.append("REPETITIVE_GENERATION_LOOP")
            if btype == "table":
                for e in validate_table(txt):
                    hard_errors.append(f"TABLE:{e}")
            hard_errors.extend(validate_latex_formulas(txt, block_type=btype))
            for cf in detect_corruption(txt, block_type=btype):
                if cf in HARD_CORRUPTION_FLAGS:
                    hard_errors.append(cf)

        # Protect 1M CPT JSONL export from corrupted scientific expressions, units, notation & exercises
        sci_sec = evaluate_scientific_integrity({"page": sec["pages"][0] if sec["pages"] else 0, "blocks": sec["blocks"]})
        if sci_sec["has_critical_error"]:
            for sf in sci_sec["flags"]:
                if sf["reason"] in {
                    "BROKEN_EQUATION_CHAIN", "UNDELIMITED_LATEX_IN_PROSE",
                    "MEASUREMENT_UNIT_CORRUPTION", "TEMPERATURE_DEGREE_CORRUPTION",
                    "SCIENTIFIC_NOTATION_CORRUPTION", "EXERCISE_CONTENT_INCOMPLETE",
                    "EQUATION_NUMBER_MISSING", "CONTENT_COMPLETENESS_LOSS",
                }:
                    hard_errors.append(f"SCIENTIFIC:{sf['reason']}")

        # Protect 1M CPT JSONL export from fragmented chemical diagrams & misclassified labels
        chem_sec = evaluate_chemical_integrity({"page": sec["pages"][0] if sec["pages"] else 0, "blocks": sec["blocks"]})
        if chem_sec["has_critical_chemical_error"]:
            for cf in chem_sec["flags"]:
                hard_errors.append(f"CHEMICAL:{cf['reason']}")

        # Protect 1M CPT JSONL export from malformed engineering tables, prose-in-table, title blocks & unverified conflicts
        eng_sec = evaluate_engineering_integrity({"page": sec["pages"][0] if sec["pages"] else 0, "blocks": sec["blocks"]})
        if eng_sec["has_critical_engineering_error"]:
            for ef in eng_sec["flags"]:
                hard_errors.append(f"ENGINEERING:{ef['reason']}")

        full_text = unicodedata.normalize(
            "NFC", "\n\n".join(b["text"] for b in sec["blocks"])
        ).strip()

        full_text = normalize_uzbek_apostrophes(full_text)
        unicode_audit = Counter()
        checked_text = normalize_uzbek_apostrophes(full_text, audit=unicode_audit)
        unicode_issues = unicode_section_issues(full_text, unicode_audit)
        if checked_text != full_text:
            unicode_issues.append("NON_IDEMPOTENT_APOSTROPHE_NORMALIZATION")
        if not full_text:
            hard_errors.append("EMPTY_SECTION")
        if LITERAL_NEWLINE_RE.search(full_text):
            hard_errors.append("LITERAL_NEWLINE_REQUIRES_SOURCE_REVIEW")
        if INTERNAL_LINE_RE.search(full_text):
            hard_errors.append("INTERNAL_PROCESSING_LABEL")
        if not unicodedata.is_normalized("NFC", full_text):
            hard_errors.append("NON_NFC_OUTPUT")

        # Never emit a standalone heading without body content or tiny broken label fragments
        if sec["blocks"] and all(b["type"] == "heading" for b in sec["blocks"]):
            defer_reasons.append("ORPHAN_HEADING_ONLY")
        elif (
            len(full_text) < 25
            and sec.get("unit_type") != "dictionary_entry"
            and not any(b["type"] in {"formula", "table", "poetry"} for b in sec["blocks"])
        ):
            defer_reasons.append("DEGENERATE_SHORT_FRAGMENT")

        # Check section completeness across milestone / missing-page boundaries
        first_p = sec["pages"][0]
        last_p = sec["pages"][-1]
        has_heading_start = bool(sec["blocks"] and sec["blocks"][0]["type"] == "heading")
        if sec["started_after_gap"] and not has_heading_start:
            defer_reasons.append(f"MISSING_PRECEDING_PAGE:{first_p - 1}")

        if not doc_complete_in_snapshot and sec_idx == len(raw_sections) and last_p == max_snap_page:
            # Milestone boundary cuts through this document — defer open trailing section
            defer_reasons.append(f"MILESTONE_BOUNDARY_INCOMPLETE_DOC:after_page_{last_p}")
        elif sec["ended_at_gap"]:
            defer_reasons.append(f"UNVERIFIED_SECTION_END:page_{last_p + 1}")

        if unresolved_table_pages.intersection(sec["pages"]):
            defer_reasons.append("UNVERIFIED_CROSS_PAGE_TABLE")
        if sec["unverified_boundary"]:
            defer_reasons.append("UNVERIFIED_HEADING_BOUNDARY")

        for issue in unicode_issues:
            if issue == "UNRESOLVED_UZBEK_APOSTROPHE" and defer_reasons:
                defer_reasons.append(issue)
            else:
                hard_errors.append(issue)
        hard_errors = sorted(set(hard_errors))
        defer_reasons = sorted(set(defer_reasons))

        title = sec["headings"][0] if sec["headings"] else (
            sec["blocks"][0]["text"].splitlines()[0] if sec["unit_type"] == "dictionary_entry" else ""
        )
        anchor = (doc_meta["sha256"], sec["anchor_page"], source_key(title), sec["unit_type"])
        anchors[anchor] += 1
        row_id = hashlib.sha256(json.dumps([*anchor, anchors[anchor]]).encode()).hexdigest()[:24]
        text_sha256 = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
        counts = _count_structural_elements(full_text, sec["blocks"])
        lang_info = classify_section_language(
            full_text,
            is_dictionary=(is_dictionary_doc or sec.get("unit_type") == "dictionary_entry"),
        )
        scripts = lang_info["scripts"]

        prov = {
            "row_id": row_id,
            "section_id": row_id,
            "section_anchor_page": sec["anchor_page"],
            "document_sha256": doc_meta["sha256"],
            "source": doc_meta["source"],
            "pdf_path": doc_meta["pdf_path"],
            "page_ids": sec["pages"],
            "pages": sec["pages"],
            "chapter": sec["chapter"],
            "section": sec["section"] or (sec["headings"][0][:200] if sec["headings"] else None),
            "heading": sec["section"] or (sec["headings"][0][:200] if sec["headings"] else None),
            "headings": sec["headings"],
            "unit_type": sec.get("unit_type", "logical_section"),
            "language": lang_info["language"],
            "is_foreign": lang_info["is_foreign"],
            "is_bilingual": lang_info["is_bilingual"],
            "paragraph_count": counts["paragraphs"],
            "formula_count": counts["formulas"],
            "table_count": counts["tables"],
            "footnote_count": counts["footnotes"],
            "characters": len(full_text),
            "char_count": len(full_text),
            "words": len(full_text.split()),
            "script_chars": scripts,
            "inference_models": sorted(sec["inference_models"]),
            "primary_models": sorted(sec["primary_models"]),
            "recovery_methods": sorted(sec["source_tiers"]),
            "source_tiers": sorted(sec["source_tiers"]),
            "candidate_refs": sorted(sec["candidate_refs"]),
            "selected_candidate_ids": sorted(sec["candidate_refs"]),
            "page_lineage": [page_sources[page] for page in sec["pages"]],
            "boundary_adjudications": [block["boundary_provenance"] for block in sec["blocks"] if "boundary_provenance" in block],
            "source_verified": bool(sec["all_source_verified"] and not hard_errors and not sec["unresolved_issues"]),
            "text_sha256": text_sha256,
            "content_sha256": text_sha256,
        }

        if hard_errors:
            doc_stats["quarantined_sections"] += 1
            quarantined.append({
                **prov,
                "quality_status": "QUARANTINED",
                "hard_errors": hard_errors,
                "text_preview": full_text[:300],
            })
        elif defer_reasons:
            doc_stats["deferred_sections"] += 1
            deferred.append({
                **prov,
                "quality_status": "DEFERRED",
                "defer_reasons": defer_reasons,
                "text_preview": full_text[:300],
            })
        else:
            if lang_info["is_foreign"]:
                doc_stats["foreign_sections"] += 1
            else:
                doc_stats["accepted_sections"] += 1
                if sec.get("unit_type") == "dictionary_entry":
                    doc_stats["dictionary_entries"] += 1
                if len(sec["pages"]) >= 2:
                    doc_stats["cross_page_sections"] += 1
            accepted.append({
                "text": full_text,
                "provenance": {
                    **prov,
                    "quality_status": "FOREIGN_SEPARATED" if lang_info["is_foreign"] else "FINAL_APPROVED",
                },
            })

    return accepted, deferred, quarantined, doc_stats


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_jsonl_integrity(jsonl_path: Path, expected_rows: int) -> dict[str, Any]:
    """Stream-verify every JSONL row: valid JSON, UTF-8 NFC, clean text field, no double-escaped newlines."""
    rows_read = 0
    empty_rows = 0
    non_nfc_rows = 0
    double_escaped_nl_rows = 0
    internal_label_rows = 0
    seen_hashes: set[str] = set()
    duplicate_rows = 0

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows_read += 1
            obj = json.loads(line)
            if list(obj.keys()) != ["text"] or not isinstance(obj["text"], str):
                raise ValueError(f"Invalid JSONL schema on row {rows_read}")
            txt = obj["text"]
            if not txt.strip():
                empty_rows += 1
            if not unicodedata.is_normalized("NFC", txt):
                non_nfc_rows += 1
            # Check for literal \n outside LaTeX commands (\neq, \nabla, \nu, \notin, \natural, \neg, \ni)
            if LITERAL_NEWLINE_RE.search(txt):
                double_escaped_nl_rows += 1
            if INTERNAL_LINE_RE.search(txt):
                internal_label_rows += 1
            h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            if h in seen_hashes:
                duplicate_rows += 1
            else:
                seen_hashes.add(h)

    passed = (
        rows_read == expected_rows
        and empty_rows == 0
        and non_nfc_rows == 0
        and double_escaped_nl_rows == 0
        and duplicate_rows == 0
        and internal_label_rows == 0
    )
    return {
        "passed": passed,
        "expected_rows": expected_rows,
        "verified_rows": rows_read,
        "empty_rows": empty_rows,
        "non_nfc_rows": non_nfc_rows,
        "double_escaped_newline_rows": double_escaped_nl_rows,
        "internal_label_rows": internal_label_rows,
        "duplicate_rows": duplicate_rows,
    }


def _build_quality_report(stats: dict[str, Any]) -> dict[str, Any]:
    """Combine corpus-wide deterministic audit counts with measured K14 ground-truth evaluations."""
    gt_eval = None
    if K14_EVAL_RESULTS_PATH.is_file():
        try:
            k14 = json.loads(K14_EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
            pr = k14.get("printed_90p_24gold") or {}
            hw = k14.get("handwritten_test120") or {}
            gt_eval = {
                "evaluation_basis": "Manually verified K14 ground-truth panels (24 visually verified printed gold pages + 120 held-out real handwritten pages). Corpus-wide pages are NOT claimed to be manually verified.",
                "raw_ocr_printed": {
                    "cer_pct": (pr.get("A_raw_ocr_native_plus_ppvl") or {}).get("norm_cer_pct"),
                    "wer_pct": (pr.get("A_raw_ocr_native_plus_ppvl") or {}).get("norm_wer_pct"),
                },
                "historical_qwen_printed": {
                    "cer_pct": (pr.get("B_historical_k14_qwen") or {}).get("norm_cer_pct"),
                    "wer_pct": (pr.get("B_historical_k14_qwen") or {}).get("norm_wer_pct"),
                },
                "zehnmind_v41_printed": {
                    "cer_pct": (pr.get("C1_k14_zehnmind_v41_300dpi") or {}).get("norm_cer_pct"),
                    "wer_pct": (pr.get("C1_k14_zehnmind_v41_300dpi") or {}).get("norm_wer_pct"),
                    "multi_engine_cer_pct": (pr.get("C2_k14_multi_engine_granite_v41") or {}).get("norm_cer_pct"),
                    "latin_cer_pct": ((pr.get("C1_k14_zehnmind_v41_300dpi") or {}).get("by_script") or {}).get("uzbek_latin", {}).get("norm_cer_pct"),
                    "cyrillic_cer_pct": ((pr.get("C1_k14_zehnmind_v41_300dpi") or {}).get("by_script") or {}).get("uzbek_cyrillic", {}).get("norm_cer_pct"),
                    "formula_accuracy_pct": (pr.get("C1_k14_zehnmind_v41_300dpi") or {}).get("formula_accuracy_pct"),
                    "formula_latex_valid_pct": (pr.get("C1_k14_zehnmind_v41_300dpi") or {}).get("formula_latex_valid_pct"),
                    "table_cell_f1_pct": (pr.get("C1_k14_zehnmind_v41_300dpi") or {}).get("table_cell_f1_pct"),
                    "numerical_accuracy_pct": (pr.get("C1_k14_zehnmind_v41_300dpi") or {}).get("numerical_accuracy_pct"),
                    "reading_order_pct": (pr.get("C1_k14_zehnmind_v41_300dpi") or {}).get("reading_order_pct"),
                },
                "raw_htr_handwritten": {
                    "cer_pct": (hw.get("A_raw_pleias_htr") or {}).get("norm_cer_pct"),
                    "wer_pct": (hw.get("A_raw_pleias_htr") or {}).get("norm_wer_pct"),
                },
                "historical_qwen_handwritten": {
                    "cer_pct": (hw.get("B_historical_k14_qwen") or {}).get("norm_cer_pct"),
                    "wer_pct": (hw.get("B_historical_k14_qwen") or {}).get("norm_wer_pct"),
                },
                "zehnmind_v41_handwritten": {
                    "cer_pct": (hw.get("C_k14_zehnmind_v41") or {}).get("norm_cer_pct"),
                    "wer_pct": (hw.get("C_k14_zehnmind_v41") or {}).get("norm_wer_pct"),
                },
            }
        except Exception:
            gt_eval = None

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpus_automated_validation_summary": {
            "snapshot_corrected_pages": stats["SNAPSHOT_CORRECTED_PAGES"],
            "quality_audited_pages": stats["QUALITY_AUDITED_PAGES"],
            "final_approved_pages": stats["FINAL_APPROVED_PAGES"],
            "exported_unique_pages": stats["EXPORTED_UNIQUE_PAGES"],
            "deferred_pages": stats["DEFERRED_PAGES"],
            "quarantined_pages": stats["QUARANTINED_PAGES"],
            "exported_sections": stats["TOTAL_SECTIONS"],
            "deferred_sections": stats["DEFERRED_SECTIONS"],
            "quarantined_sections": stats["QUARANTINED_SECTIONS"],
            "note": "Automated deterministic & source-aware validation across snapshot pages; not manually verified page-by-page.",
        },
        "measured_ground_truth_evaluation": gt_eval,
    }


def run_milestone_export(
    output_dir: Path = MILESTONE_1M_DIR,
    main_db: Path = DB,
    quality_db: Path = QUALITY_DB,
    milestone_target: int = MILESTONE_TARGET_PAGES,
    tokenizer_path: str | None = None,
    max_docs: int = 0,
    force_below_milestone: bool = False,
    use_pdf_outline: bool = True,
    frozen_from: Path | None = None,
    documents: tuple[str, ...] = (),
    quality_reader: sqlite3.Connection | None = None,
    quality_read_at: str | None = None,
) -> dict[str, Any]:
    """Execute crash-safe, streaming, single-file milestone dataset export."""
    started = time.perf_counter()
    if output_dir.resolve() == MILESTONE_1M_DIR.resolve():
        raise ValueError("The original milestone is held. Run a repaired staging generation from its frozen checkpoint.")
    if not (frozen_from or force_below_milestone or max_docs):
        raise ValueError("An unbounded export must use a preserved frozen checkpoint")
    if frozen_from and frozen_from.resolve().parent == output_dir.resolve():
        raise ValueError("Repair staging must be separate from the frozen checkpoint directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    export_db = output_dir / "export_checkpoint.sqlite"

    # Check SSD free space before writing
    free_bytes = shutil.disk_usage(output_dir).free
    if free_bytes < MIN_FREE_DISK_BYTES:
        raise RuntimeError(f"Insufficient SSD free space ({free_bytes / (1024**3):.2f} GiB < 10 GiB)")

    mconn = init_milestone_db(export_db)
    try:
        st = get_state(mconn)
        if st.get("frozen_from") and not frozen_from:
            raise ValueError("Resume this generation with --frozen-from and the pinned tokenizer")
        if frozen_from:
            if not st.get("snapshot_status"):
                copy_frozen_membership(mconn, frozen_from, documents=documents)
                st = get_state(mconn)
            elif st.get("frozen_from") != str(frozen_from.resolve()):
                raise ValueError("Repair checkpoint was seeded from a different snapshot")
            elif st.get("frozen_membership_mode") == "ATTACHED_READ_ONLY":
                attach_frozen_membership(mconn, frozen_from)
            if documents and set(documents) != {
                row[0] for row in mconn.execute("SELECT document_sha256 FROM snapshot_docs")
            }:
                raise ValueError("Repair checkpoint has different document membership")
        if st.get("export_status") == "COMPLETED" and (output_dir / "uzbek_corpus_1m.jsonl").is_file():
            print("Milestone export already COMPLETED; skipping duplicate run.", flush=True)
            return json.loads((output_dir / "dataset_statistics.json").read_text(encoding="utf-8"))

        # Phase 1: Freeze immutable snapshot (idempotent across restarts)
        snap_info = freeze_milestone_snapshot(
            mconn,
            main_db=main_db,
            milestone_target=milestone_target,
            max_docs=max_docs,
            force_below_milestone=force_below_milestone,
        )
        if snap_info.get("below_milestone"):
            return {"status": "WAITING", "unique_corrected_pages": snap_info["snapshot_unique_pages"]}

        # Phase 2: Load best candidate decisions (read-only) & local CPT tokenizer
        with sqlite3.connect(f"file:{main_db}?mode=ro", uri=True, timeout=60) as rconn:
            rconn.execute("PRAGMA query_only=ON")
            best_candidates = _load_best_candidates(rconn)

        qconn = quality_reader or (
            sqlite3.connect(f"file:{quality_db}?mode=ro", uri=True, timeout=60)
            if quality_db.is_file()
            else None
        )
        if qconn is not None:
            qconn.execute("PRAGMA query_only=ON")

        tokenizer, tok_label, tok_rev = resolve_local_tokenizer_with_revision(tokenizer_path)
        if frozen_from and (tokenizer is None or not tok_rev):
            raise ValueError("Repair requires a pinned local tokenizer snapshot")
        if st.get("tokenizer_revision") and (tok_rev or "N/A") != st["tokenizer_revision"]:
            raise ValueError("Tokenizer revision differs from the staging checkpoint")
        lineage_map, job_ts_map = _load_lineage_and_ts_maps(main_db)

        # Prepare streaming temp outputs (append mode with crash-safe byte truncation on resume!)
        final_jsonl = output_dir / "uzbek_corpus_1m.jsonl"
        final_prov = output_dir / "provenance_manifest.jsonl"
        final_def = output_dir / "deferred_sections.jsonl"
        final_quar = output_dir / "quarantine_manifest.jsonl"
        final_foreign = output_dir / "foreign_sections.jsonl"
        tmp_jsonl = output_dir / "uzbek_corpus_1m.jsonl.tmp"
        tmp_prov = output_dir / "provenance_manifest.jsonl.tmp"
        tmp_def = output_dir / "deferred_sections.jsonl.tmp"
        tmp_quar = output_dir / "quarantine_manifest.jsonl.tmp"
        tmp_foreign = output_dir / "foreign_sections.jsonl.tmp"

        # Determine already-done documents and cumulative counters for crash-safe resume
        st = get_state(mconn)
        done_docs = mconn.execute("SELECT COUNT(*) FROM snapshot_docs WHERE export_status = 'done'").fetchone()[0]
        stream_paths = dict(zip(
            ("tmp_jsonl_bytes", "tmp_prov_bytes", "tmp_def_bytes", "tmp_quar_bytes", "tmp_foreign_bytes"),
            (tmp_jsonl, tmp_prov, tmp_def, tmp_quar, tmp_foreign), strict=True,
        ))
        if any(path.exists() for path in stream_paths.values()) and st.get("staging_protocol") != "2":
            raise ValueError("Unowned staging files found. Use a new repair directory to preserve existing bytes.")
        prepare_streams(stream_paths, st, has_committed_docs=bool(done_docs))
        agg = Counter(json.loads(st.get("running_agg_json", "{}")))
        row_counter = int(agg["TOTAL_JSONL_ROWS"])
        audited_before = agg["QUALITY_AUDITED_PAGES"]

        pending_docs = mconn.execute("""
            SELECT document_sha256, source, pdf_path, doc_complete_in_snapshot
            FROM snapshot_docs
            WHERE export_status != 'done'
            ORDER BY document_sha256
        """).fetchall()
        total_docs_all = mconn.execute("SELECT COUNT(*) FROM snapshot_docs").fetchone()[0]

        set_state(
            mconn,
            quality_audit_status="IN_PROGRESS",
            section_assembly_status="IN_PROGRESS",
            export_status="EXPORTING",
            tokenizer_used=tok_label or "N/A",
            tokenizer_revision=tok_rev or "N/A",
            staging_protocol="2",
        )

        last_state_flush = time.monotonic()

        try:
            with (
                tmp_jsonl.open("a", encoding="utf-8") as f_jsonl,
                tmp_prov.open("a", encoding="utf-8") as f_prov,
                tmp_def.open("a", encoding="utf-8") as f_def,
                tmp_quar.open("a", encoding="utf-8") as f_quar,
                tmp_foreign.open("a", encoding="utf-8") as f_foreign,
            ):
                for doc_i, (sha, source, pdf_path, doc_complete_int) in enumerate(pending_docs, start=done_docs + 1):
                    seen_chapters = set()
                    sp_rows = mconn.execute("""
                        SELECT document_sha256, page, job_id, source, pdf_path,
                               ocr_json_path, output_path, correction_status
                        FROM snapshot_pages
                        WHERE document_sha256 = ?
                        ORDER BY page
                    """, (sha,)).fetchall()
                    snap_pages = [
                        {
                            "document_sha256": r[0], "page": int(r[1]), "job_id": r[2],
                            "source": r[3], "pdf_path": r[4], "ocr_json_path": r[5],
                            "output_path": r[6], "correction_status": r[7],
                        }
                        for r in sp_rows
                    ]
                    all_snap_pnums = {r["page"] for r in snap_pages}

                    approved_pages, skipped_reasons, quar_pages, pstats = _resolve_doc_pages(
                        sha,
                        snap_pages,
                        best_candidates,
                        qconn,
                        lineage_map=lineage_map,
                        job_ts_map=job_ts_map,
                    )
                    if frozen_from and use_pdf_outline:
                        snapshot_by_page = {entry["page"]: entry for entry in snap_pages}
                        for recovered in recover_native_gaps(pdf_path, approved_pages, all_snap_pnums):
                            page = recovered["page"]
                            entry = snapshot_by_page[page]
                            recovered["primary_model"], recovered["primary_provenance_status"] = lineage_map.get(
                                (entry["job_id"], page), ("UNKNOWN", "UNKNOWN"),
                            )
                            recovered["source_job_id"] = entry["job_id"]
                            approved_pages.append(recovered)
                            skipped_reasons.pop(page, None)
                            quar_pages = [record for record in quar_pages if record["page"] != page]
                            pstats["final_approved_pages"] += 1
                            agg["NATIVE_GAP_PAGES_RECOVERED"] += 1
                    for qp in quar_pages:
                        f_quar.write(json.dumps({"kind": "page", **qp}, ensure_ascii=False) + "\n")

                    doc_meta = {"sha256": sha, "source": source, "pdf_path": pdf_path}
                    acc_secs, def_secs, quar_secs, dstats = assemble_milestone_document(
                        doc_meta,
                        approved_pages,
                        doc_complete_in_snapshot=bool(doc_complete_int),
                        all_snapshot_page_nums=all_snap_pnums,
                        skipped_page_reasons=skipped_reasons,
                        use_pdf_outline=use_pdf_outline,
                        is_dictionary_doc=bool(pstats.get("is_dictionary_doc")),
                    )

                    if st.get("normalization_revision") and mconn.execute(
                        "SELECT 1 FROM sqlite_master WHERE name='predecessor_sections'"
                    ).fetchone():
                        from uzbek_corpus.pipeline.milestone_reconcile import retain_section_identities

                        retain_section_identities(mconn, sha, acc_secs)

                    doc_exported_pages: set[int] = set()
                    doc_deferred_pages: set[int] = {
                        pid for pid, rsn in skipped_reasons.items() if rsn.startswith("unresolved:")
                    }
                    doc_quarantined_pages: set[int] = {
                        pid for pid, rsn in skipped_reasons.items() if not rsn.startswith("unresolved:")
                    }

                    doc_acc_written = 0
                    doc_foreign_pages = set()
                    doc_duplicate_pages = set()
                    for sec in acc_secs:
                        prov = sec["provenance"]
                        tsha = prov["text_sha256"]
                        text = sec["text"]
                        tok_cnt = (
                            len(tokenizer.encode(text, add_special_tokens=False))
                            if tokenizer is not None
                            else 0
                        )

                        if prov.get("is_foreign"):
                            f_foreign.write(json.dumps({"text": text, "provenance": {**prov, "training_tokens": tok_cnt if tokenizer is not None else None}}, ensure_ascii=False) + "\n")
                            doc_foreign_pages.update(prov["page_ids"])
                            agg["FOREIGN_SECTIONS"] += 1
                            if tokenizer is not None:
                                agg["FOREIGN_LANGUAGE_TOKENS"] += tok_cnt
                            continue

                        exists = mconn.execute(
                            "SELECT text_sha256 FROM exported_section_hashes WHERE text_sha256 = ? OR row_id = ?",
                            (tsha, prov["row_id"]),
                        ).fetchall()
                        if exists:
                            if any(existing != tsha for existing, in exists):
                                raise ValueError(f"Section anchor has conflicting content: {prov['row_id']}")
                            agg["DUPLICATE_SECTIONS_SKIPPED"] += 1
                            doc_duplicate_pages.update(prov["page_ids"])
                            continue

                        row_counter += 1
                        doc_acc_written += 1

                        f_jsonl.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                        prov_row = {
                            "row_id": prov["row_id"],
                            "section_id": prov["row_id"],
                            **({"previous_text_sha256": prov["previous_text_sha256"]}
                               if "previous_text_sha256" in prov else {}),
                            "section_anchor_page": prov["section_anchor_page"],
                            "processing_revision": "SEC-v1.1",
                            "normalization_revision": st.get("normalization_revision", "UNORM-v1.1"),
                            "row_index": row_counter,
                            "document_sha256": prov["document_sha256"],
                            "source": prov["source"],
                            "page_ids": prov["page_ids"],
                            "pages": prov["page_ids"],
                            "chapter": prov["chapter"],
                            "section": prov["section"],
                            "heading": prov["section"],
                            "unit_type": prov.get("unit_type", "logical_section"),
                            "language": prov.get("language", "uzbek_latin"),
                            "is_bilingual": bool(prov.get("is_bilingual")),
                            "paragraph_count": prov["paragraph_count"],
                            "formula_count": prov["formula_count"],
                            "table_count": prov["table_count"],
                            "footnote_count": prov["footnote_count"],
                            "characters": prov["characters"],
                            "words": prov["words"],
                            "script_chars": prov["script_chars"],
                            "char_count": prov["characters"],
                            "quality_status": prov["quality_status"],
                            "inference_models": prov["inference_models"],
                            "primary_models": prov.get("primary_models") or prov["inference_models"],
                            "page_lineage": prov["page_lineage"],
                            "boundary_adjudications": prov["boundary_adjudications"],
                            "recovery_methods": prov.get("source_tiers") or [],
                            "selected_candidate_ids": prov.get("candidate_refs") or [],
                            "source_verified": prov["source_verified"],
                            "training_tokens": tok_cnt if tokenizer is not None else None,
                            "token_count": tok_cnt if tokenizer is not None else 0,
                            "text_sha256": tsha,
                            "content_sha256": tsha,
                        }
                        f_prov.write(json.dumps(prov_row, ensure_ascii=False) + "\n")
                        mconn.execute(
                            "INSERT INTO exported_section_hashes (text_sha256, row_id, row_index) VALUES (?, ?, ?)",
                            (tsha, prov["row_id"], row_counter),
                        )

                        doc_exported_pages.update(prov["page_ids"])
                        if prov["chapter"]:
                            ck = (sha, prov["chapter"])
                            if ck not in seen_chapters:
                                seen_chapters.add(ck)
                                agg["TOTAL_CHAPTERS"] += 1
                        agg["TOTAL_SECTIONS"] += 1
                        agg["TOTAL_JSONL_ROWS"] += 1
                        agg["TOTAL_PARAGRAPHS"] += prov["paragraph_count"]
                        agg["TOTAL_FORMULAS"] += prov["formula_count"]
                        agg["TOTAL_TABLES"] += prov["table_count"]
                        agg["TOTAL_FOOTNOTES"] += prov["footnote_count"]
                        agg["TOTAL_CHARACTERS"] += prov["characters"]
                        agg["TOTAL_WORDS"] += prov["words"]
                        if tokenizer is not None:
                            agg["TOTAL_TRAINING_TOKENS"] += tok_cnt
                            lang_tag = prov.get("language", "")
                            if lang_tag.startswith("bilingual_"):
                                agg["BILINGUAL_TOKENS"] += tok_cnt
                            elif lang_tag == "uzbek_cyrillic":
                                agg["UZBEK_CYRILLIC_TOKENS"] += tok_cnt
                            elif lang_tag == "uzbek_mixed":
                                agg["UZBEK_MIXED_TOKENS"] += tok_cnt
                            else:
                                agg["UZBEK_LATIN_TOKENS"] += tok_cnt
                        sc = prov["script_chars"]
                        agg["UZBEK_LATIN_CHARACTERS"] += sc["uzbek_latin"]
                        agg["UZBEK_CYRILLIC_CHARACTERS"] += sc["uzbek_cyrillic"]
                        agg["ARABIC_CHARACTERS"] += sc["arabic"]
                        agg["OTHER_SCRIPT_CHARACTERS"] += sc["other"]
                        for im in prov["inference_models"]:
                            agg[f"MODEL_SECTIONS::{im}"] += 1

                    for ds in def_secs:
                        f_def.write(json.dumps(ds, ensure_ascii=False) + "\n")
                        doc_deferred_pages.update(ds["page_ids"])
                        agg["DEFERRED_SECTIONS"] += 1

                    for qs in quar_secs:
                        f_quar.write(json.dumps({"kind": "section", **qs}, ensure_ascii=False) + "\n")
                        doc_quarantined_pages.update(qs["page_ids"])
                        agg["QUARANTINED_SECTIONS"] += 1

                    # Track fully exported vs partially exported physical pages separately
                    doc_partially_exported = doc_exported_pages & (
                        doc_deferred_pages | doc_quarantined_pages | doc_foreign_pages | doc_duplicate_pages
                    )
                    doc_fully_exported = doc_exported_pages - doc_partially_exported
                    doc_deferred_only = doc_deferred_pages - doc_exported_pages - doc_quarantined_pages
                    doc_quar_only = doc_quarantined_pages - doc_exported_pages

                    for ep in doc_exported_pages:
                        cov_st = "partially_exported" if ep in doc_partially_exported else "fully_exported"
                        mconn.execute(
                            """
                            INSERT INTO exported_pages_registry (document_sha256, page, coverage_status, updated_at)
                            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                            ON CONFLICT(document_sha256, page) DO UPDATE SET
                                coverage_status = CASE
                                    WHEN exported_pages_registry.coverage_status = 'fully_exported' THEN 'fully_exported'
                                    ELSE excluded.coverage_status
                                END,
                                updated_at = CURRENT_TIMESTAMP
                            """,
                            (sha, ep, cov_st),
                        )

                    agg["TOTAL_DOCUMENTS"] += 1 if doc_acc_written > 0 else 0
                    agg["QUALITY_AUDITED_PAGES"] += pstats["quality_audited_pages"]
                    agg["FINAL_APPROVED_PAGES"] += pstats["final_approved_pages"]
                    agg["EXPORTED_UNIQUE_PAGES"] += len(doc_exported_pages)
                    agg["FULLY_EXPORTED_PAGES"] += len(doc_fully_exported)
                    agg["PARTIALLY_EXPORTED_PAGES"] += len(doc_partially_exported)
                    agg["DEFERRED_PAGES"] += len(doc_deferred_only)
                    agg["QUARANTINED_PAGES"] += len(doc_quar_only)
                    covered = doc_exported_pages | doc_deferred_pages | doc_quarantined_pages
                    agg["FOREIGN_ONLY_PAGES"] += len(doc_foreign_pages - covered)
                    agg["DUPLICATE_ONLY_PAGES"] += len(doc_duplicate_pages - covered - doc_foreign_pages)
                    agg["UNCLASSIFIED_PAGES"] += len(all_snap_pnums - covered - doc_foreign_pages - doc_duplicate_pages)
                    agg["CROSS_PAGE_MERGES"] += dstats["cross_page_merges"]
                    agg["CROSS_PAGE_SECTIONS"] += dstats["cross_page_sections"]
                    agg["DICTIONARY_ENTRIES"] += dstats["dictionary_entries"]
                    agg["FALSE_HEADINGS_CORRECTED"] += dstats["false_headings_corrected"]
                    agg["WATERMARKS_REMOVED"] += dstats["watermark_blocks_removed"] + dstats["watermark_lines_removed"]
                    agg["RUNNING_HEADERS_REMOVED"] += dstats["running_headers_removed"]

                    mconn.execute("""
                        UPDATE snapshot_docs
                        SET export_status = 'done',
                            accepted_sections = ?,
                            deferred_sections = ?,
                            quarantined_sections = ?,
                            validated_pages = ?,
                            exported_pages = ?,
                            deferred_pages = ?,
                            quarantined_pages = ?,
                            updated_at = COALESCE(?, CURRENT_TIMESTAMP)
                        WHERE document_sha256 = ?
                    """, (
                        doc_acc_written, len(def_secs), len(quar_secs),
                        pstats["final_approved_pages"], len(doc_exported_pages),
                        len(doc_deferred_only), len(doc_quar_only), quality_read_at, sha,
                    ))

                    now_m = time.monotonic()
                    if (now_m - last_state_flush) >= 3.0 or doc_i == total_docs_all:
                        last_state_flush = now_m
                        offsets = sync_streams(stream_paths, (f_jsonl, f_prov, f_def, f_quar, f_foreign))
                        elapsed = max(time.perf_counter() - started, 0.001)
                        set_state(
                            mconn,
                            docs_completed=doc_i,
                            docs_total=total_docs_all,
                            quality_audited_pages=agg["QUALITY_AUDITED_PAGES"],
                            validated_pages=agg["FINAL_APPROVED_PAGES"],
                            exported_pages=agg["EXPORTED_UNIQUE_PAGES"],
                            fully_exported_pages=agg["FULLY_EXPORTED_PAGES"],
                            partially_exported_pages=agg["PARTIALLY_EXPORTED_PAGES"],
                            deferred_pages=agg["DEFERRED_PAGES"],
                            quarantined_pages=agg["QUARANTINED_PAGES"],
                            completed_sections=agg["TOTAL_SECTIONS"],
                            jsonl_rows=agg["TOTAL_JSONL_ROWS"],
                            training_tokens=agg["TOTAL_TRAINING_TOKENS"] if tokenizer is not None else "N/A",
                            export_elapsed_sec=round(elapsed, 2),
                            export_throughput_pps=round((agg["QUALITY_AUDITED_PAGES"] - audited_before) / elapsed, 2),
                            jsonl_size_bytes=offsets["tmp_jsonl_bytes"],
                            **offsets,
                            running_agg_json=dict(agg),
                        )
        finally:
            if qconn is not None and quality_reader is None:
                qconn.close()

        # Phase 3: Integrity verification before atomic finalization
        set_state(
            mconn,
            quality_audit_status="COMPLETED",
            section_assembly_status="COMPLETED",
            export_status="VERIFYING_INTEGRITY",
        )
        integrity = _verify_jsonl_integrity(tmp_jsonl, expected_rows=int(agg["TOTAL_JSONL_ROWS"]))
        if not integrity["passed"]:
            set_state(mconn, export_status="FAILED_INTEGRITY", integrity_error=json.dumps(integrity))
            raise RuntimeError(f"Milestone export failed integrity verification: {integrity}")

        reconciliation = reconcile_staging(mconn, tmp_jsonl, tmp_prov, strict=True)
        if reconciliation.get("checkpoint_tokens", 0) != agg["TOTAL_TRAINING_TOKENS"]:
            raise ValueError("Manifest and checkpoint token totals differ")
        if frozen_from:
            coverage_total = sum(agg[key] for key in (
                "FULLY_EXPORTED_PAGES", "PARTIALLY_EXPORTED_PAGES", "DEFERRED_PAGES", "QUARANTINED_PAGES",
                "FOREIGN_ONLY_PAGES", "DUPLICATE_ONLY_PAGES", "UNCLASSIFIED_PAGES", "LEGACY_OTHER_EXCLUDED_PAGES",
            ))
            if coverage_total != int(st["snapshot_corrected_pages"]):
                raise ValueError("Page coverage categories do not reconcile to frozen membership")
            stats = {
                **agg, "status": "AWAITING_SOURCE_VALIDATION", "tokenizer": f"{tok_label}@{tok_rev}",
                "reconciliation": reconciliation, "integrity": integrity,
                "export_throughput_pages_per_second": float(get_state(mconn).get("export_throughput_pps", 0)),
            }
            atomic_json(output_dir / "staging_report.json", stats, fsync=True)
            set_state(mconn, export_status="AWAITING_SOURCE_VALIDATION", export_verified=0,
                      integrity_error="", legacy_other_excluded_pages=agg["LEGACY_OTHER_EXCLUDED_PAGES"])
            return stats

        # Atomic replacement of all streamed outputs
        tmp_jsonl.replace(final_jsonl)
        tmp_prov.replace(final_prov)
        tmp_def.replace(final_def)
        tmp_quar.replace(final_quar)
        tmp_foreign.replace(final_foreign)

        # Compute file sizes & SHA-256 checksums + section length distribution from provenance
        file_size_bytes = final_jsonl.stat().st_size
        file_sha256 = _sha256_file(final_jsonl)
        prov_sha256 = _sha256_file(final_prov)
        def_sha256 = _sha256_file(final_def)
        quar_sha256 = _sha256_file(final_quar)
        foreign_sha256 = _sha256_file(final_foreign)

        char_lens: list[int] = []
        tok_lens: list[int] = []
        sec_meta_list: list[dict[str, Any]] = []
        if final_prov.is_file():
            with final_prov.open("r", encoding="utf-8") as pf:
                for ln in pf:
                    if not ln.strip():
                        continue
                    pr = json.loads(ln)
                    sec_meta_list.append(pr)
                    char_lens.append(int(pr.get("char_count") or pr.get("characters") or 0))
                    if tokenizer is not None:
                        tok_lens.append(int(pr.get("token_count") or pr.get("training_tokens") or 0))

        def _dist_stats(vals: list[int]) -> dict[str, float | int]:
            if not vals:
                return {"avg": 0.0, "median": 0, "p95": 0, "max": 0}
            s = sorted(vals)
            n = len(s)
            return {
                "avg": round(sum(s) / n, 2),
                "median": s[n // 2],
                "p95": s[min(n - 1, int(n * 0.95))],
                "max": s[-1],
            }

        char_dist = _dist_stats(char_lens)
        tok_dist = _dist_stats(tok_lens) if tok_lens else None

        st = get_state(mconn)
        elapsed_total = round(time.perf_counter() - started, 2)
        stats: dict[str, Any] = {
            "MILESTONE_TARGET_PAGES": milestone_target,
            "SNAPSHOT_CORRECTED_PAGES": int(st.get("snapshot_corrected_pages", 0)),
            "QUALITY_AUDITED_PAGES": int(agg["QUALITY_AUDITED_PAGES"]),
            "FINAL_APPROVED_PAGES": int(agg["FINAL_APPROVED_PAGES"]),
            "EXPORTED_UNIQUE_PAGES": int(agg["EXPORTED_UNIQUE_PAGES"]),
            "FULLY_EXPORTED_PAGES": int(agg["FULLY_EXPORTED_PAGES"]),
            "PARTIALLY_EXPORTED_PAGES": int(agg["PARTIALLY_EXPORTED_PAGES"]),
            "DEFERRED_PAGES": int(agg["DEFERRED_PAGES"]),
            "QUARANTINED_PAGES": int(agg["QUARANTINED_PAGES"]),
            "TOTAL_DOCUMENTS": int(agg["TOTAL_DOCUMENTS"]),
            "TOTAL_CHAPTERS": int(agg["TOTAL_CHAPTERS"]),
            "TOTAL_SECTIONS": int(agg["TOTAL_SECTIONS"]),
            "TOTAL_JSONL_ROWS": int(agg["TOTAL_JSONL_ROWS"]),
            "CROSS_PAGE_SECTIONS": int(agg["CROSS_PAGE_SECTIONS"]),
            "DICTIONARY_ENTRIES": int(agg["DICTIONARY_ENTRIES"]),
            "FALSE_HEADINGS_CORRECTED": int(agg["FALSE_HEADINGS_CORRECTED"]),
            "FOREIGN_SECTIONS": int(agg["FOREIGN_SECTIONS"]),
            "DEFERRED_SECTIONS": int(agg["DEFERRED_SECTIONS"]),
            "QUARANTINED_SECTIONS": int(agg["QUARANTINED_SECTIONS"]),
            "DUPLICATE_SECTIONS_SKIPPED": int(agg["DUPLICATE_SECTIONS_SKIPPED"]),
            "TOTAL_PARAGRAPHS": int(agg["TOTAL_PARAGRAPHS"]),
            "TOTAL_CHARACTERS": int(agg["TOTAL_CHARACTERS"]),
            "TOTAL_WORDS": int(agg["TOTAL_WORDS"]),
            "TOTAL_TRAINING_TOKENS": int(agg["TOTAL_TRAINING_TOKENS"]) if tokenizer is not None else None,
            "UZBEK_LATIN_TOKENS": int(agg["UZBEK_LATIN_TOKENS"]) if tokenizer is not None else None,
            "UZBEK_CYRILLIC_TOKENS": int(agg["UZBEK_CYRILLIC_TOKENS"]) if tokenizer is not None else None,
            "UZBEK_MIXED_TOKENS": int(agg["UZBEK_MIXED_TOKENS"]) if tokenizer is not None else None,
            "BILINGUAL_TOKENS": int(agg["BILINGUAL_TOKENS"]) if tokenizer is not None else None,
            "FOREIGN_LANGUAGE_TOKENS": int(agg["FOREIGN_LANGUAGE_TOKENS"]) if tokenizer is not None else None,
            "TOKENIZER_USED": tok_label,
            "TOKENIZER_REVISION": tok_rev,
            "SECTION_CHAR_LENGTH_STATS": char_dist,
            "SECTION_TOKEN_LENGTH_STATS": tok_dist,
            "UZBEK_LATIN_CHARACTERS": int(agg["UZBEK_LATIN_CHARACTERS"]),
            "UZBEK_CYRILLIC_CHARACTERS": int(agg["UZBEK_CYRILLIC_CHARACTERS"]),
            "ARABIC_CHARACTERS": int(agg["ARABIC_CHARACTERS"]),
            "OTHER_SCRIPT_CHARACTERS": int(agg["OTHER_SCRIPT_CHARACTERS"]),
            "TOTAL_FORMULAS": int(agg["TOTAL_FORMULAS"]),
            "TOTAL_TABLES": int(agg["TOTAL_TABLES"]),
            "TOTAL_FOOTNOTES": int(agg["TOTAL_FOOTNOTES"]),
            "CROSS_PAGE_MERGES": int(agg["CROSS_PAGE_MERGES"]),
            "WATERMARKS_REMOVED": int(agg["WATERMARKS_REMOVED"]),
            "RUNNING_HEADERS_REMOVED": int(agg["RUNNING_HEADERS_REMOVED"]),
            "MODEL_SECTION_PROVENANCE": {
                k.split("::", 1)[1]: int(v)
                for k, v in agg.items()
                if k.startswith("MODEL_SECTIONS::")
            },
            "FILE_SIZE_BYTES": file_size_bytes,
            "FILE_SIZE_GIB": round(file_size_bytes / (1024**3), 4),
            "FILE_SHA256": file_sha256,
            "OUTPUT_FILE": str(final_jsonl),
            "FOREIGN_SECTIONS_FILE": str(final_foreign),
            "ELAPSED_SECONDS": elapsed_total,
            "EXPORT_THROUGHPUT_PAGES_PER_SEC": round(int(agg["QUALITY_AUDITED_PAGES"]) / max(elapsed_total, 0.001), 2),
            "ENCODING": "UTF-8",
            "UNICODE_NORMALIZATION": "NFC",
            "FORMAT": "JSONL",
            "TRAINING_FIELD": "text",
            "TRAINING_UNIT": "logical_section",
            "ACTIVE_INFERENCE_MODEL_POLICY": ALLOWED_MODEL,
            "ADDITIONAL_LLM_API_CALLS": 0,
            "GENERATED_AT_UTC": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

        quality_report = _build_quality_report(stats)
        integrity_report = {
            **integrity,
            "output_file": str(final_jsonl),
            "file_size_bytes": file_size_bytes,
            "file_sha256": file_sha256,
            "provenance_sha256": prov_sha256,
            "deferred_sha256": def_sha256,
            "quarantine_sha256": quar_sha256,
            "foreign_sha256": foreign_sha256,
            "verified_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

        atomic_json(output_dir / "dataset_statistics.json", stats, fsync=True)
        atomic_json(output_dir / "quality_report.json", quality_report, fsync=True)
        atomic_json(output_dir / "integrity_report.json", integrity_report, fsync=True)

        # Register immutable semantic release CPT-v1.0.0 in the Dataset Version Registry (zero duplication)
        if max_docs == 0 and not force_below_milestone:
            try:
                from uzbek_corpus.pipeline.dataset_versioning import RELEASES_DIR, register_dataset_release
                tok_desc = f"{tok_label}@{tok_rev}" if tok_label and tok_rev else (tok_label or "unspecified")
                register_dataset_release(
                    release_id="CPT-v1.0.0",
                    jsonl_path=final_jsonl,
                    sections_meta=sec_meta_list,
                    parent_release_id=None,
                    milestone_target=milestone_target,
                    unique_exported_pages=int(agg["EXPORTED_UNIQUE_PAGES"]),
                    fully_exported_pages=int(agg["FULLY_EXPORTED_PAGES"]),
                    partially_exported_pages=int(agg["PARTIALLY_EXPORTED_PAGES"]),
                    training_tokens=int(agg["TOTAL_TRAINING_TOKENS"]) if tokenizer is not None else 0,
                    tokenizer_id=tok_desc,
                    quality_metrics=quality_report,
                    deferred_sections=int(agg["DEFERRED_SECTIONS"]),
                    quarantined_sections=int(agg["QUARANTINED_SECTIONS"]),
                )
                rel_dir = RELEASES_DIR / "CPT-v1.0.0"
                for extra in (final_def, final_quar, final_foreign):
                    dst = rel_dir / extra.name
                    if extra.is_file() and not dst.exists():
                        try:
                            os.link(extra, dst)
                        except OSError:
                            dst.symlink_to(extra.resolve())
                # Refresh release SHA256SUMS to cover all release files
                rel_files = [
                    rel_dir / n for n in (
                        final_jsonl.name, "release_manifest.json", "provenance_manifest.jsonl",
                        "dataset_statistics.json", "quality_report.json", "integrity_report.json",
                        "deferred_sections.jsonl", "quarantine_manifest.jsonl", "foreign_sections.jsonl",
                    ) if (rel_dir / n).is_file()
                ]
                (rel_dir / "SHA256SUMS").write_text(
                    "".join(f"{_sha256_file(p)}  {p.name}\n" for p in rel_files),
                    encoding="utf-8",
                )
            except Exception as _reg_err:
                print(f"[milestone_exporter] Dataset release registration note: {_reg_err}", flush=True)

        # Write SHA256SUMS covering all milestone deliverables
        sum_files = [
            final_jsonl,
            final_prov,
            output_dir / "dataset_statistics.json",
            output_dir / "quality_report.json",
            output_dir / "integrity_report.json",
            final_def,
            final_quar,
            final_foreign,
        ]
        sums_lines = [f"{_sha256_file(p)}  {p.name}" for p in sum_files]
        tmp_sums = output_dir / "SHA256SUMS.tmp"
        tmp_sums.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
        tmp_sums.replace(output_dir / "SHA256SUMS")

        set_state(
            mconn,
            snapshot_status="FROZEN",
            quality_audit_status="COMPLETED",
            section_assembly_status="COMPLETED",
            export_status="COMPLETED",
            export_verified=1,
            validated_pages=stats["FINAL_APPROVED_PAGES"],
            exported_pages=stats["EXPORTED_UNIQUE_PAGES"],
            fully_exported_pages=stats["FULLY_EXPORTED_PAGES"],
            partially_exported_pages=stats["PARTIALLY_EXPORTED_PAGES"],
            deferred_pages=stats["DEFERRED_PAGES"],
            quarantined_pages=stats["QUARANTINED_PAGES"],
            completed_sections=stats["TOTAL_SECTIONS"],
            jsonl_rows=stats["TOTAL_JSONL_ROWS"],
            training_tokens=stats["TOTAL_TRAINING_TOKENS"] if stats["TOTAL_TRAINING_TOKENS"] is not None else "N/A",
            jsonl_size_bytes=file_size_bytes,
            file_sha256=file_sha256,
            output_file=str(final_jsonl),
            export_elapsed_sec=elapsed_total,
            export_throughput_pps=stats["EXPORT_THROUGHPUT_PAGES_PER_SEC"],
            completed_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        return stats
    finally:
        mconn.close()


def watch_and_export(
    output_dir: Path = MILESTONE_1M_DIR,
    milestone_target: int = MILESTONE_TARGET_PAGES,
    poll_interval_sec: int = 30,
    tokenizer_path: str | None = None,
) -> None:
    """Persistent watcher daemon: polls read-only DB and triggers milestone export automatically once >= 1M."""
    if output_dir.resolve() == MILESTONE_1M_DIR.resolve():
        raise ValueError("The original milestone is held. Use --run-now with --frozen-from for repair staging.")
    output_dir.mkdir(parents=True, exist_ok=True)
    export_db = output_dir / "export_checkpoint.sqlite"
    mconn = init_milestone_db(export_db)
    st = get_state(mconn)
    if not st.get("export_status"):
        set_state(
            mconn,
            milestone_target_pages=milestone_target,
            snapshot_status="WAITING",
            quality_audit_status="WAITING",
            section_assembly_status="WAITING",
            export_status="ARMED_WAITING_FOR_MILESTONE",
            watcher_pid=os.getpid(),
            output_file=str(output_dir / "uzbek_corpus_1m.jsonl"),
        )
    else:
        set_state(mconn, watcher_pid=os.getpid())
    mconn.close()

    print(
        f"===== MILESTONE 1M EXPORT WATCHER ARMED (PID {os.getpid()}) =====\n"
        f"Target: {milestone_target:,} unique corrected pages | Poll: {poll_interval_sec}s | "
        f"Output: {output_dir / 'uzbek_corpus_1m.jsonl'}",
        flush=True,
    )

    while True:
        try:
            mconn = init_milestone_db(export_db)
            st = get_state(mconn)
            cur_status = st.get("export_status", "")
            counts = count_unique_corrected_pages_fast(DB)
            corr_pages = counts["corrected_pages"]

            if cur_status == "COMPLETED" and (output_dir / "uzbek_corpus_1m.jsonl").is_file():
                set_state(mconn, watcher_pid=os.getpid(), last_checked_corrected_pages=corr_pages)
                mconn.close()
                print(f"[MILESTONE] Export already COMPLETED ({st.get('jsonl_rows')} rows). Watcher exiting cleanly.", flush=True)
                return

            set_state(
                mconn,
                watcher_pid=os.getpid(),
                last_checked_corrected_pages=corr_pages,
            )
            mconn.close()

            if corr_pages >= milestone_target or cur_status in {"IN_PROGRESS", "EXPORTING", "VERIFYING_INTEGRITY"}:
                print(
                    f"[MILESTONE TRIGGERED] Corrected pages={corr_pages:,} >= {milestone_target:,}! "
                    f"Starting automatic milestone dataset export (production continues uninterrupted)...",
                    flush=True,
                )
                with exclusive_lock(MILESTONE_1M_LOCK):
                    stats = run_milestone_export(
                        output_dir=output_dir,
                        milestone_target=milestone_target,
                        tokenizer_path=tokenizer_path,
                    )
                if stats.get("status") == "WAITING":
                    print(
                        f"[MILESTONE] Deduplicated unique pages ({stats['unique_corrected_pages']:,}) "
                        f"still below {milestone_target:,}; continuing to watch.",
                        flush=True,
                    )
                else:
                    print(
                        f"[MILESTONE COMPLETED] Rows={stats['TOTAL_JSONL_ROWS']:,} | "
                        f"Pages={stats['EXPORTED_UNIQUE_PAGES']:,} | "
                        f"Tokens={stats['TOTAL_TRAINING_TOKENS']} | "
                        f"SHA256={stats['FILE_SHA256']}",
                        flush=True,
                    )
                    return
        except Exception as err:
            print(f"[MILESTONE WATCHER ERROR] {type(err).__name__}: {err}", flush=True)

        time.sleep(poll_interval_sec)


def publish_reviewed_milestone(staging: Path, review_file: Path) -> dict[str, Any]:
    """Promote an independently reviewed repair generation without overwriting a release."""
    from uzbek_corpus.pipeline.dataset_versioning import REGISTRY_DB, register_dataset_release
    from uzbek_corpus.pipeline.milestone_package import COMPANION_NAMES

    release_id = "CPT-v1.0.0"
    target_dir = MILESTONE_1M_DIR
    target = target_dir / "uzbek_corpus_1m.jsonl"
    report = json.loads((staging / "staging_report.json").read_text(encoding="utf-8"))
    review = json.loads(review_file.read_text(encoding="utf-8"))
    checks = {"section_boundaries", "source_reading_order", "unicode_and_paragraphs", "tables",
              "mathematics_and_chemistry", "dictionaries_and_languages", "coverage_and_exclusions"}
    required = review.get("checks", {})
    if (review.get("source_sections_reviewed", 0) < 30 or any(required.get(key) is not True for key in checks)
            or not report["integrity"]["passed"] or not report.get("TOTAL_JSONL_ROWS")):
        raise ValueError("The full-generation source and integrity review is incomplete")

    if review.get("redistribution_authorized") is not True or not review.get("redistribution_evidence"):
        raise ValueError("Publication requires documented redistribution authorization")

    jsonl = staging / "uzbek_corpus_1m.jsonl.tmp"
    provenance = staging / "provenance_manifest.jsonl.tmp"
    digest = _sha256_file(jsonl)
    if digest != review.get("dataset_sha256") or _sha256_file(provenance) != review.get("provenance_sha256"):
        raise ValueError("The review hashes do not match this staged dataset")

    def copy_verified(source: Path, dest: Path) -> None:
        expected = _sha256_file(source)
        if dest.exists():
            if not dest.is_file() or _sha256_file(dest) != expected:
                raise FileExistsError(f"Output path already contains different data: {dest}")
            return
        with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=f".{dest.name}.", delete=False) as stream:
            partial = Path(stream.name)
            try:
                with source.open("rb") as input_stream:
                    shutil.copyfileobj(input_stream, stream, length=2**20)
                stream.flush()
                os.fsync(stream.fileno())
                if _sha256_file(partial) != expected:
                    raise ValueError(f"Publication copy did not verify: {dest.name}")
                partial.replace(dest)
                directory = os.open(dest.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            finally:
                partial.unlink(missing_ok=True)

    def publish_json(name: str, value: dict[str, Any]) -> None:
        prepared = staging / f"{name}.validated"
        atomic_json(prepared, value)
        copy_verified(prepared, target_dir / name)

    with (exclusive_lock(MILESTONE_1M_LOCK), exclusive_lock(staging / "export.lock"),
          exclusive_lock(staging / "semantic_revalidation.lock")):
        conn = init_milestone_db(staging / "export_checkpoint.sqlite")
        try:
            state = get_state(conn)
            if (Path(state.get("frozen_from", ".")) != MILESTONE_1M_DIR / "export_checkpoint.sqlite"
                    or state.get("snapshot_corrected_pages") != "1000092"
                    or state.get("docs_completed") != state.get("snapshot_documents")
                    or state.get("export_status") not in {"AWAITING_SOURCE_VALIDATION", "COMPLETED"}):
                raise ValueError("Publication requires the complete original frozen generation")
            from uzbek_corpus.pipeline.milestone_reconcile import (
                NORMALIZATION_REVISION, audit_normalization, recovery_revisions, unincorporated_cross_page_revisions,
            )

            if state.get("normalization_revision") != NORMALIZATION_REVISION:
                raise ValueError("Publication requires the current Unicode normalization revision")
            conn.execute("ATTACH DATABASE ? AS quality", (QUALITY_DB.resolve().as_uri() + "?mode=ro",))
            attach_frozen_membership(conn, Path(state["frozen_from"]))
            if (recovery_revisions(conn) != json.loads(state["recovery_revisions_json"])
                    or unincorporated_cross_page_revisions(conn)):
                raise ValueError("New recovery revisions require incremental reassembly and source review")
            unicode_audit = audit_normalization(jsonl, state)
            saved_normalization = json.loads((staging / "normalization_report.json").read_text())
            if (unicode_audit["dataset_sha256"] != digest
                    or saved_normalization["dataset_sha256"] != digest
                    or saved_normalization["provenance_sha256"] != review["provenance_sha256"]):
                raise ValueError("Normalization report is not bound to the reviewed streams")
            integrity = _verify_jsonl_integrity(jsonl, report["TOTAL_JSONL_ROWS"])
            if not integrity["passed"]:
                raise ValueError("Reviewed stream failed the integrity gate")
            if (report.get("UNCLASSIFIED_PAGES", 0) or report.get("LEGACY_OTHER_EXCLUDED_PAGES", 0)) and not review.get("unclassified_page_evidence"):
                raise ValueError("Unclassified source pages require exclusion evidence")
            pairs = reconcile_staging(conn, jsonl, provenance, strict=True)
            if (pairs.get("checkpoint_rows") != report["TOTAL_JSONL_ROWS"]
                    or pairs.get("checkpoint_tokens") != report["TOTAL_TRAINING_TOKENS"]):
                raise ValueError("Staging, checkpoint and tokenizer totals disagree")
            if (not state.get("tokenizer_revision") or state["tokenizer_revision"] == "N/A"
                    or not report["tokenizer"].endswith("@" + state["tokenizer_revision"])):
                raise ValueError("Pinned tokenizer revision is missing or inconsistent")
            with sqlite3.connect(REGISTRY_DB.resolve().as_uri() + "?mode=ro", uri=True) as registry:
                existing = registry.execute(
                    "SELECT jsonl_sha256,manifest_path FROM dataset_releases WHERE release_id=?", (release_id,)
                ).fetchone()
            if existing and existing[0] != digest:
                raise FileExistsError(f"{release_id} is already registered with a different dataset hash")

            package = json.loads((staging / "release_manifest.json").read_text())
            if (package["dataset_sha256"] != digest or package["provenance_sha256"] != review["provenance_sha256"]
                    or package["training_rows"] != report["TOTAL_JSONL_ROWS"]
                    or package["training_tokens"] != report["TOTAL_TRAINING_TOKENS"]):
                raise ValueError("Delivery package and reviewed stage disagree")
            if any(_sha256_file(staging / name) != expected for name, expected in package["artifacts"].items()):
                raise ValueError("A staged delivery companion changed after package verification")
            sources = {
                "section_provenance.jsonl": provenance,
                "deferred_sections.jsonl": staging / "deferred_sections.jsonl.tmp",
                "quarantined_sections.jsonl": staging / "quarantine_manifest.jsonl.tmp",
                "foreign_sections.jsonl": staging / "foreign_sections.jsonl.tmp",
                **{name: staging / name for name in COMPANION_NAMES},
            }
            if (recovery_revisions(conn) != json.loads(state["recovery_revisions_json"])
                    or unincorporated_cross_page_revisions(conn)):
                raise ValueError("Recovery advanced while verifying release artifacts")
            for name, source in sources.items():
                copy_verified(source, target_dir / name)
            publish_json("dataset_statistics.json", {**report, **package["manifest_coverage"],
                                                    "status": "COMPLETED", "release_id": release_id})
            publish_json("quality_report.json", review)
            publish_json("integrity_report.json", {**report["integrity"], "jsonl_sha256": digest})
            copy_verified(jsonl, target)

            if existing:
                manifest_path = Path(existing[1])
                release = json.loads(manifest_path.read_text(encoding="utf-8"))
            else:
                from uzbek_corpus.pipeline.dataset_versioning import RELEASES_DIR

                with provenance.open(encoding="utf-8") as records:
                    release = register_dataset_release(
                        release_id=release_id, jsonl_path=target, sections_meta=(json.loads(line) for line in records),
                        unique_exported_pages=report["EXPORTED_UNIQUE_PAGES"],
                        fully_exported_pages=report["FULLY_EXPORTED_PAGES"],
                        partially_exported_pages=report["PARTIALLY_EXPORTED_PAGES"],
                        training_tokens=report["TOTAL_TRAINING_TOKENS"], tokenizer_id=report["tokenizer"],
                        quality_metrics=review, deferred_sections=report.get("DEFERRED_SECTIONS", 0),
                        quarantined_sections=report.get("QUARANTINED_SECTIONS", 0), reference_jsonl=True,
                        normalization_revision=NORMALIZATION_REVISION,
                        delivery_artifacts={name: _sha256_file(target_dir / name) for name in sources},
                    )
                manifest_path = RELEASES_DIR / release_id / "release_manifest.json"
            copy_verified(manifest_path, target_dir / "release_manifest.json")
            names = (*sources, target.name, "dataset_statistics.json", "quality_report.json",
                     "integrity_report.json", "release_manifest.json")
            sums = "".join(f"{_sha256_file(target_dir / name)}  {name}\n" for name in names)
            checksum = staging / "SHA256SUMS.validated"
            checksum.write_text(sums, encoding="utf-8")
            copy_verified(checksum, target_dir / "SHA256SUMS")
            set_state(conn, export_status="COMPLETED", export_verified=1, file_sha256=digest, output_file=str(target))
            return release
        finally:
            conn.close()


def revalidate_semantic_documents(staging: Path, *, limit=12, documents=(), receipt_dir=None) -> dict[str, int]:
    """Reassemble documents whose current source-verified recovery revisions changed."""
    from uzbek_corpus.pipeline.milestone_reconcile import recovery_revisions, unincorporated_cross_page_revisions

    db = staging / "export_checkpoint.sqlite"
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=4) as stage:
        state = get_state(stage)
        frozen_from = Path(state["frozen_from"])
        stage.execute("ATTACH DATABASE ? AS quality", (QUALITY_DB.resolve().as_uri() + "?mode=ro",))
        stage.execute("ATTACH DATABASE ? AS frozen", (frozen_from.resolve().as_uri() + "?mode=ro",))
        stage.execute("PRAGMA query_only=ON")
        stage.execute("BEGIN")
        stage.row_factory = sqlite3.Row
        revisions = recovery_revisions(stage)
        cross_page = unincorporated_cross_page_revisions(stage)
        consumed = json.loads(state.get("recovery_revisions_json", "{}"))
        selected = stage.execute("SELECT * FROM snapshot_docs WHERE export_status='done' ORDER BY updated_at").fetchall()
        explicit = set(documents)
        out = receipt_dir or staging / "semantic_revalidation"
        out.mkdir(exist_ok=True)
        candidates = {}
        backlog = 0
        for doc in selected:
            sha = doc["document_sha256"]
            revision = revisions.get(sha)
            if explicit:
                if sha not in explicit:
                    continue
            elif revision == consumed.get(sha) and sha not in cross_page:
                continue
            receipt = out / f"{sha}.json"
            if not explicit and receipt.is_file():
                previous = json.loads(receipt.read_text(encoding="utf-8"))
                if (previous.get("recovery_revision") == revision
                        and previous.get("cross_page_revision") == cross_page.get(sha)):
                    continue
            backlog += 1
            if len(candidates) < limit:
                candidates[sha] = doc
        if not candidates:
            return {"revalidated_documents": 0, "changed_documents": 0}
        old_rows = defaultdict(set)
        prov_path = staging / "provenance_manifest.jsonl.tmp"
        committed_bytes = int(state.get("tmp_prov_bytes", 0))
        with prov_path.open("rb") as manifest:
            while manifest.tell() < committed_bytes:
                row = json.loads(manifest.readline())
                if row["document_sha256"] in candidates:
                    old_rows[row["document_sha256"]].add((row["row_id"], row["text_sha256"]))
        counts = Counter()
        with sqlite3.connect(DB.resolve().as_uri() + "?mode=ro", uri=True, timeout=4) as correction:
            for sha, doc in candidates.items():
                frozen_pages = [dict(row) for row in stage.execute(
                    "SELECT * FROM frozen.snapshot_pages WHERE document_sha256=? ORDER BY page", (sha,),
                )]
                historical = _load_best_candidates(correction, job_ids={p["job_id"] for p in frozen_pages})
                approved, skipped, page_quarantine, evidence = _resolve_doc_pages(sha, frozen_pages, historical, stage)
                membership = {p["page"] for p in frozen_pages}
                for candidate in recover_native_gaps(doc["pdf_path"], approved, membership):
                    approved.append(candidate)
                    skipped.pop(candidate["page"], None)
                    page_quarantine = [r for r in page_quarantine if r["page"] != candidate["page"]]
                accepted, deferred, quarantined, _ = assemble_milestone_document(
                    {"sha256": sha, "source": doc["source"], "pdf_path": doc["pdf_path"]}, approved,
                    doc_complete_in_snapshot=bool(doc["doc_complete_in_snapshot"]),
                    all_snapshot_page_nums=membership, skipped_page_reasons=skipped,
                    is_dictionary_doc=bool(evidence["is_dictionary_doc"]),
                )
                rows = {(r["provenance"]["row_id"], r["provenance"]["text_sha256"]) for r in accepted
                        if not r["provenance"]["is_foreign"]}
                changed = rows != old_rows[sha]
                atomic_json(out / f"{sha}.json", {
                    "document_sha256": sha, "recovery_revision": revisions.get(sha),
                    "staged_generation": staging.name,
                    "cross_page_revision": cross_page.get(sha),
                    "staged_rows_changed": changed, "previous_row_count": len(old_rows[sha]),
                    "replacement_sections": accepted, "deferred_sections": deferred,
                    "quarantine": [{"kind": "page", **row} for row in page_quarantine]
                                  + [{"kind": "section", **row} for row in quarantined],
                })
                counts["revalidated_documents"] += 1
                counts["changed_documents"] += int(changed)
        return {**counts, "pending_documents": backlog - len(candidates)}


def cli() -> None:
    parser = argparse.ArgumentParser(
        description="Automatic 1,000,000-page milestone CPT dataset export controller."
    )
    parser.add_argument("--watch", action="store_true", help="Run persistent watcher triggering automatically at 1M pages")
    parser.add_argument("--run-now", action="store_true", help="Run export immediately (requires >= target or --force)")
    parser.add_argument("--force", action="store_true", help="Allow export below milestone target (for pilot verification)")
    parser.add_argument("--target", type=int, default=MILESTONE_TARGET_PAGES)
    parser.add_argument("--poll-interval", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, default=MILESTONE_1M_DIR)
    parser.add_argument("--max-docs", type=int, default=0)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--frozen-from", type=Path, help="Seed repair staging from an existing frozen checkpoint")
    parser.add_argument("--document", action="append", default=[], help="Frozen document SHA for an isolated source pilot")
    parser.add_argument("--publish-review", type=Path, help="Promote a complete staging generation with its hash-bound quality review")
    parser.add_argument("--revalidate-semantic", action="store_true", help="Reassemble affected staged documents into review receipts")
    parser.add_argument("--watch-incremental", action="store_true", help="Continuously commit recovered document revisions")
    parser.add_argument("--reconcile-from", type=Path, help="Build a verified successor from a completed staging generation")
    parser.add_argument("--prepare-package", action="store_true", help="Prepare review companions for a verified stage")
    parser.add_argument("--no-pdf-outline", action="store_true")
    args = parser.parse_args()
    if args.frozen_from and not args.run_now:
        parser.error("--frozen-from requires --run-now")
    if args.document and not (args.frozen_from or args.revalidate_semantic):
        parser.error("--document requires --frozen-from")

    if args.watch_incremental:
        from uzbek_corpus.pipeline.milestone_reconcile import watch_incremental

        if any((args.watch, args.run_now, args.revalidate_semantic, args.reconcile_from,
                args.prepare_package, args.publish_review)) or not args.tokenizer:
            parser.error("--watch-incremental requires the production staging anchor and pinned --tokenizer")
        watch_incremental(args.output_dir, args.tokenizer, args.poll_interval)
    elif args.prepare_package:
        from uzbek_corpus.pipeline.milestone_package import prepare_package
        from uzbek_corpus.pipeline.milestone_reconcile import active_generation

        if args.watch or args.run_now or args.publish_review or args.revalidate_semantic or args.reconcile_from:
            parser.error("--prepare-package requires a verified staging --output-dir")
        generation = active_generation(args.output_dir)
        with exclusive_lock(generation / "export.lock"):
            print(json.dumps(prepare_package(generation), ensure_ascii=False))
    elif args.reconcile_from:
        from uzbek_corpus.pipeline.milestone_reconcile import reconcile_generation

        if args.watch or args.run_now or args.publish_review or args.revalidate_semantic or not args.tokenizer:
            parser.error("--reconcile-from requires a new --output-dir and the pinned --tokenizer")
        print(json.dumps(reconcile_generation(args.reconcile_from, args.output_dir, args.tokenizer), ensure_ascii=False))
    elif args.publish_review:
        if args.watch or args.run_now or args.output_dir.resolve() == MILESTONE_1M_DIR.resolve():
            parser.error("--publish-review requires --output-dir pointing to the repaired staging directory")
        from uzbek_corpus.pipeline.milestone_reconcile import active_generation

        anchor = MILESTONE_1M_DIR / "sec-v1.1-reconciled"
        with exclusive_lock(anchor / "activation.lock"):
            generation = active_generation(anchor)
            if args.output_dir.resolve() not in (anchor.resolve(), generation.resolve()):
                parser.error("--publish-review requires the current verified generation")
            print(json.dumps(publish_reviewed_milestone(generation, args.publish_review), ensure_ascii=False, indent=2))
    elif args.revalidate_semantic:
        if args.run_now or args.output_dir.resolve() == MILESTONE_1M_DIR.resolve():
            parser.error("--revalidate-semantic requires the repaired staging directory")
        from uzbek_corpus.pipeline.milestone_reconcile import active_generation

        with exclusive_lock(args.output_dir / "semantic_revalidation.lock"):
            while True:
                try:
                    result = revalidate_semantic_documents(
                        active_generation(args.output_dir), documents=tuple(args.document),
                        receipt_dir=args.output_dir / "semantic_revalidation",
                    )
                    if result["revalidated_documents"] or not args.watch:
                        print(json.dumps(result), flush=True)
                except (OSError, KeyError, sqlite3.Error) as exc:
                    if not args.watch:
                        raise
                    print(f"[semantic_revalidation] {type(exc).__name__}: {exc}", flush=True)
                if not args.watch:
                    break
                time.sleep(max(30, args.poll_interval))
    elif args.watch:
        watch_and_export(
            output_dir=args.output_dir,
            milestone_target=args.target,
            poll_interval_sec=args.poll_interval,
            tokenizer_path=args.tokenizer,
        )
    elif args.run_now:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        lock = MILESTONE_1M_LOCK if args.output_dir.resolve() == MILESTONE_1M_DIR.resolve() else args.output_dir / "export.lock"
        with exclusive_lock(lock):
            stats = run_milestone_export(
                output_dir=args.output_dir,
                milestone_target=args.target,
                tokenizer_path=args.tokenizer,
                max_docs=args.max_docs,
                force_below_milestone=args.force,
                use_pdf_outline=not args.no_pdf_outline,
                frozen_from=args.frozen_from,
                documents=tuple(args.document),
            )
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    else:
        counts = count_unique_corrected_pages_fast(DB)
        rem = max(0, args.target - counts["corrected_pages"])
        print(json.dumps({
            "milestone_target_pages": args.target,
            "current_corrected_pages": counts["corrected_pages"],
            "remaining_to_milestone": rem,
            "progress_percent": round(min(100.0, counts["corrected_pages"] / max(args.target, 1) * 100.0), 4),
        }, indent=2))


if __name__ == "__main__":
    cli()
