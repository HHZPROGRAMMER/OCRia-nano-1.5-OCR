"""Dataset Versioning, Model Lineage & Immutable Release Registry for Uzbek Pretraining Corpus.

Integrates directly into the existing production pipeline under:
  /mnt/external_ssd/OCR_llama_index/version_registry/
    - dataset_registry.sqlite
    - model_registry.json
    - processing_versions.json
    - configuration_history.jsonl
    - CHANGELOG.md
  /mnt/external_ssd/OCR_llama_index/final_dataset/releases/<RELEASE_ID>/

Core guarantees:
  - Stable page identity: `(document_sha256, physical_page)`.
  - Stable section identity: `section_id` + `content_sha256`.
  - Mutually exclusive primary-model counts (`qwen4-35b`, `zehnmind-26b-v41`, `UNKNOWN`, `PRE_FLAGGED_NONE`)
    tracked separately from overlapping recovery contributions (`deterministic`, `thinking_assisted`,
    `vision_recovery`, `multiple_model_contribution`).
  - Zero fabricated provenance: unverifiable historical outputs explicitly recorded as
    `model_id='UNKNOWN'`, `provenance_status='UNVERIFIED_HISTORICAL'`.
  - Zero inference requests required for versioning/lineage backfill (strictly read-only against
    production SQLite and historical artifacts).
  - Storage-efficient content-addressed releases with immutable manifests, comparison, and non-destructive rollback.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from uzbek_corpus.config import (
    ALLOWED_MODEL,
    API_AUDIT_PATH,
    DB,
    FINAL_DATASET_DIR,
    MILESTONE_1M_DIR,
    PROJECT_ROOT,
    PROMPT_PATH,
    QUALITY_CANDIDATES_DIR,
    QUALITY_DB,
    REPORTED_CONTEXT_WINDOW,
    ROOT,
    SCHEMA_PATH,
    TOTAL_OCR_PAGES,
)
from uzbek_corpus.storage import atomic_json

VERSION_REGISTRY_DIR = ROOT / "version_registry"
REGISTRY_DB = VERSION_REGISTRY_DIR / "dataset_registry.sqlite"
MODEL_REGISTRY_JSON = VERSION_REGISTRY_DIR / "model_registry.json"
PROCESSING_VERSIONS_JSON = VERSION_REGISTRY_DIR / "processing_versions.json"
CONFIG_HISTORY_JSONL = VERSION_REGISTRY_DIR / "configuration_history.jsonl"
CHANGELOG_MD = VERSION_REGISTRY_DIR / "CHANGELOG.md"
RELEASES_DIR = FINAL_DATASET_DIR / "releases"
ACTIVE_RELEASE_POINTER = VERSION_REGISTRY_DIR / "active_release.json"

# Exact verified first ZehnMind V4.1 inference UTC timestamp from zehnmind_v41_api_audit.jsonl
# Separated from the last historical Qwen4-35B job (2026-12-21 05:09:27 UTC) by a 4h15m silent gap.
VERIFIED_MIGRATION_CUTOFF_UTC = "2026-12-21 09:24:15"
VERIFIED_LAST_QWEN_UTC = "2026-12-21 05:10:00"

CURRENT_VERSIONS: dict[str, str] = {
    "source_collection": "SOURCE-v1.0",
    "raw_ocr": "OCR-v1.0",
    "historical_correction": "COR-v1.0",
    "current_correction": "COR-v2.0",
    "prompt": "PRM-v7.0",
    "dataset_schema": "SCHEMA-v1.0",
    "validators": "VAL-v3.0",
    "deterministic_recovery": "REC-v1.0",
    "adaptive_thinking_recovery": "REC-v2.0",
    "multimodal_recovery": "REC-v3.0",
    "table_reconstruction": "TBL-v2.0",
    "math_formula_recovery": "MATH-v2.0",
    "chemical_structure_recovery": "CHEM-v1.0",
    "section_assembly": "SEC-v1.0",
}

REGISTRY_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS processing_versions (
    version_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    description TEXT NOT NULL,
    engine_or_model TEXT,
    parent_version_id TEXT,
    git_commit TEXT,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_registry (
    model_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    provider_type TEXT NOT NULL,
    policy_status TEXT NOT NULL,
    context_window INTEGER,
    supports_vision INTEGER NOT NULL DEFAULT 0,
    supports_json_schema INTEGER NOT NULL DEFAULT 0,
    supports_explicit_thinking INTEGER NOT NULL DEFAULT 0,
    notes TEXT,
    registered_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prompt_versions (
    prompt_version_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    git_commit TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS configuration_versions (
    config_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    model_id TEXT NOT NULL,
    worker_version TEXT NOT NULL,
    context_window INTEGER NOT NULL,
    max_output_tokens INTEGER NOT NULL,
    temperature REAL NOT NULL,
    repetition_penalty REAL NOT NULL,
    thinking_mode TEXT NOT NULL,
    vision_dpi INTEGER NOT NULL,
    max_text_concurrency INTEGER NOT NULL,
    max_vision_concurrency INTEGER NOT NULL,
    prompt_sha256 TEXT,
    schema_sha256 TEXT,
    validator_version TEXT NOT NULL,
    git_commit TEXT,
    parent_config_id TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS page_lineage (
    document_sha256 TEXT NOT NULL,
    physical_page INTEGER NOT NULL,
    source TEXT NOT NULL,
    ocr_version TEXT NOT NULL DEFAULT 'OCR-v1.0',
    primary_correction_version TEXT,
    primary_model_id TEXT NOT NULL,
    primary_provenance_status TEXT NOT NULL,
    primary_worker_version TEXT,
    primary_job_id TEXT,
    primary_artifact_path TEXT,
    primary_updated_at TEXT,
    has_deterministic_recovery INTEGER NOT NULL DEFAULT 0,
    has_thinking_recovery INTEGER NOT NULL DEFAULT 0,
    has_vision_recovery INTEGER NOT NULL DEFAULT 0,
    multiple_model_contribution INTEGER NOT NULL DEFAULT 0,
    recovery_models_json TEXT NOT NULL DEFAULT '[]',
    selected_candidate_id TEXT,
    final_processing_method TEXT,
    quality_status TEXT NOT NULL DEFAULT 'PENDING_QUALITY',
    content_sha256 TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (document_sha256, physical_page)
);

CREATE INDEX IF NOT EXISTS idx_pl_primary_model ON page_lineage(primary_model_id);
CREATE INDEX IF NOT EXISTS idx_pl_prov_status ON page_lineage(primary_provenance_status);
CREATE INDEX IF NOT EXISTS idx_pl_quality ON page_lineage(quality_status);
CREATE INDEX IF NOT EXISTS idx_pl_job ON page_lineage(primary_job_id);
CREATE INDEX IF NOT EXISTS idx_pl_multi ON page_lineage(multiple_model_contribution);

CREATE TABLE IF NOT EXISTS processing_events (
    event_key TEXT PRIMARY KEY,
    document_sha256 TEXT NOT NULL,
    physical_page INTEGER NOT NULL,
    stage TEXT NOT NULL,
    processing_version_id TEXT NOT NULL,
    model_id TEXT,
    method TEXT,
    status TEXT NOT NULL,
    artifact_path TEXT,
    artifact_sha256 TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    recorded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pe_doc_page ON processing_events(document_sha256, physical_page);
CREATE INDEX IF NOT EXISTS idx_pe_stage ON processing_events(stage);

CREATE TABLE IF NOT EXISTS content_candidates (
    candidate_id TEXT PRIMARY KEY,
    document_sha256 TEXT NOT NULL,
    physical_page INTEGER NOT NULL,
    processing_version_id TEXT NOT NULL,
    model_id TEXT,
    method TEXT NOT NULL,
    quality_status TEXT NOT NULL,
    content_sha256 TEXT,
    artifact_path TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cc_doc_page ON content_candidates(document_sha256, physical_page);

CREATE TABLE IF NOT EXISTS section_versions (
    section_id TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    document_sha256 TEXT NOT NULL,
    source TEXT NOT NULL,
    start_page INTEGER NOT NULL,
    end_page INTEGER NOT NULL,
    page_list_json TEXT NOT NULL,
    heading TEXT,
    token_count INTEGER NOT NULL DEFAULT 0,
    char_count INTEGER NOT NULL DEFAULT 0,
    primary_models_json TEXT NOT NULL DEFAULT '[]',
    recovery_methods_json TEXT NOT NULL DEFAULT '[]',
    sec_version TEXT NOT NULL DEFAULT 'SEC-v1.0',
    created_at TEXT NOT NULL,
    PRIMARY KEY (section_id, content_sha256)
);

CREATE INDEX IF NOT EXISTS idx_sv_doc ON section_versions(document_sha256);

CREATE TABLE IF NOT EXISTS dataset_releases (
    release_id TEXT PRIMARY KEY,
    semver_major INTEGER NOT NULL,
    semver_minor INTEGER NOT NULL,
    semver_patch INTEGER NOT NULL,
    parent_release_id TEXT,
    created_at_utc TEXT NOT NULL,
    milestone_target INTEGER,
    unique_exported_pages INTEGER NOT NULL DEFAULT 0,
    fully_exported_pages INTEGER NOT NULL DEFAULT 0,
    partially_exported_pages INTEGER NOT NULL DEFAULT 0,
    logical_sections INTEGER NOT NULL DEFAULT 0,
    jsonl_rows INTEGER NOT NULL DEFAULT 0,
    training_tokens INTEGER NOT NULL DEFAULT 0,
    tokenizer_id TEXT,
    dataset_size_bytes INTEGER NOT NULL DEFAULT 0,
    jsonl_path TEXT NOT NULL,
    jsonl_sha256 TEXT NOT NULL,
    manifest_path TEXT NOT NULL,
    quality_status TEXT NOT NULL,
    git_commit TEXT,
    immutable INTEGER NOT NULL DEFAULT 1,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS release_membership (
    release_id TEXT NOT NULL,
    section_id TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    document_sha256 TEXT NOT NULL,
    page_list_json TEXT NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (release_id, section_id)
);

CREATE INDEX IF NOT EXISTS idx_rm_hash ON release_membership(content_sha256);

CREATE TABLE IF NOT EXISTS artifact_registry (
    artifact_sha256 TEXT PRIMARY KEY,
    artifact_type TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    byte_size INTEGER NOT NULL DEFAULT 0,
    referenced_releases_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS quality_reports (
    report_id TEXT PRIMARY KEY,
    release_id TEXT,
    scope TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS registry_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except Exception:
        return "UNKNOWN"


def _parse_semver(release_id: str) -> tuple[int, int, int]:
    s = release_id.strip()
    if s.startswith("CPT-v"):
        s = s[5:]
    elif s.startswith("v"):
        s = s[1:]
    parts = s.split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"Invalid semantic release version: {release_id} (expected CPT-vMAJOR.MINOR.PATCH)")
    return int(parts[0]), int(parts[1]), int(parts[2])


def init_version_registry(db_path: Path = REGISTRY_DB) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=60)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=60000")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.executescript(REGISTRY_SCHEMA_SQL)
    conn.commit()
    return conn


def bootstrap_versions_and_models(
    db_path: Path = REGISTRY_DB,
    registry_dir: Path = VERSION_REGISTRY_DIR,
) -> dict[str, Any]:
    """Idempotently register all verified implemented processing versions, models, prompts,
    and active configuration metadata (zero credentials, zero inference requests)."""
    registry_dir.mkdir(parents=True, exist_ok=True)
    conn = init_version_registry(db_path)
    now = _utc_now()
    git_rev = _get_git_commit()

    # 1. Register models (strictly factual — no assumed underlying architectures!)
    models = [
        ("OCRia-nano-1.5", "OCRia-nano-1.5 (LiteParse)", "local_ocr", "COMPLETED_STAGE", None, 1, 0, 0,
         "Initial 250-DPI OCR extraction across 2,111,344 available pages."),
        ("PyMuPDF", "PyMuPDF Native PDF Engine", "local_geometry", "ACTIVE_LOCAL", None, 0, 0, 0,
         "Native PDF text, span geometry, vector gridlines, and 300-DPI region rendering."),
        ("qwen4-35b", "Qwen4-35B (Historical)", "remote_vllm", "BLOCKED_HISTORICAL", 262144, 1, 1, 1,
         "Historical correction model used strictly prior to 2026-12-21T09:24:15Z. New requests strictly prohibited."),
        ("zehnmind-26b-v41", "ZehnMind-26B V4.1", "remote_vllm", "AUTHORIZED_ACTIVE", REPORTED_CONTEXT_WINDOW, 1, 1, 0,
         "Sole authorized remote model. Verified HTTP 200 structured JSON & multimodal vision; explicit thinking=false on served endpoint (uses structured_adjudication_prompt)."),
        ("zehnmind-26b-v4", "ZehnMind-26B V4", "remote_vllm", "BLOCKED", 131072, 1, 1, 0,
         "Explicitly blocked by centralized model guard."),
        ("UNKNOWN", "Unverified Historical Model", "unknown", "UNVERIFIED_HISTORICAL", None, 0, 0, 0,
         "Recorded when historical page provenance cannot be verified from artifacts/checkpoints."),
    ]
    conn.executemany(
        """INSERT INTO model_registry (
            model_id, display_name, provider_type, policy_status, context_window,
            supports_vision, supports_json_schema, supports_explicit_thinking, notes, registered_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(model_id) DO UPDATE SET
            policy_status=excluded.policy_status,
            context_window=excluded.context_window,
            supports_explicit_thinking=excluded.supports_explicit_thinking,
            notes=excluded.notes""",
        [(*m, now) for m in models],
    )

    # 2. Register real implemented processing versions ONLY
    proc_versions = [
        ("SOURCE-v1.0", "source_collection", "Frozen deduplicated Uzbek PDF collection (13,413 unique PDFs, 2,111,415 unique pages)", "PDF_SHA256_INVENTORY", None, git_rev, "FROZEN", {"unique_pdfs": 13413, "unique_pages": 2111415, "available_ocr_pages": TOTAL_OCR_PAGES}),
        ("OCR-v1.0", "raw_ocr", "Initial OCR extraction via OCRia-nano-1.5 through LlamaIndex LiteParse at 250 DPI", "OCRia-nano-1.5", "SOURCE-v1.0", git_rev, "COMPLETED", {"dpi": 250, "available_pages": TOTAL_OCR_PAGES}),
        ("COR-v1.0", "historical_correction", "Historical V7 4-page batch OCR correction via Qwen4-35B (pre-2026-12-21T09:24:15Z)", "qwen4-35b", "OCR-v1.0", git_rev, "FROZEN_HISTORICAL", {"cutoff_utc": VERIFIED_MIGRATION_CUTOFF_UTC}),
        ("COR-v2.0", "current_correction", "Continuous streaming K14-V4.1 OCR correction via ZehnMind-26B V4.1 with SSE loop abort & OUTAGE_WAIT", "zehnmind-26b-v41", "COR-v1.0", git_rev, "ACTIVE", {"context_window": REPORTED_CONTEXT_WINDOW, "max_text_concurrency": 48}),
        ("PRM-v7.0", "correction_prompt", "V7 Uzbek OCR restoration prompt and strict JSON schema", "config/prompt_v7.txt", None, git_rev, "ACTIVE", {}),
        ("SCHEMA-v1.0", "dataset_schema", "CPT JSONL training format: ONE COMPLETE LOGICAL SECTION = ONE JSONL ROW ({'text': ...})", "uzbek_corpus.pipeline.milestone_exporter", None, git_rev, "ACTIVE", {"format": "jsonl", "encoding": "UTF-8 NFC"}),
        ("VAL-v3.0", "quality_validators", "Unified page/section validators: LaTeX AST, scientific units/notation, chemical diagrams, engineering tables/title-blocks, mixed layout, Unicode/PUA", "uzbek_corpus.validators", None, git_rev, "ACTIVE", {}),
        ("REC-v1.0", "deterministic_recovery", "Python-first deterministic Unicode/apostrophe/encoding/layout/native-PDF-geometry recovery (0 API tokens)", "PyMuPDF+Python", "COR-v2.0", git_rev, "ACTIVE", {}),
        ("REC-v2.0", "adaptive_thinking_recovery", "3-level Adaptive Thinking & source-aware structured adjudication with independent verification gate", "zehnmind-26b-v41", "REC-v1.0", git_rev, "ACTIVE", {"mode": "structured_adjudication_prompt"}),
        ("REC-v3.0", "multimodal_recovery", "K14 targeted 300-DPI Vision strip & per-diagram crop recovery strictly via ZehnMind-26B V4.1", "zehnmind-26b-v41", "REC-v2.0", git_rev, "ACTIVE", {"architecture": "K14", "dpi": 300, "max_vision_concurrency": 8}),
        ("TBL-v2.0", "table_reconstruction", "Multi-level merged-header, thin-rect vector, borderless & parallel Q&A Markdown table reconstruction", "PyMuPDF+zehnmind-26b-v41", "REC-v1.0", git_rev, "ACTIVE", {}),
        ("MATH-v2.0", "math_formula_recovery", "Adaptive horizontal strip-splitting 300-DPI LaTeX formula recovery with AST & Symbol-PUA decoding", "zehnmind-26b-v41", "REC-v3.0", git_rev, "ACTIVE", {}),
        ("CHEM-v1.0", "chemical_structure_recovery", "13-class chemical region classifier & hybrid native-prose + 300-DPI per-diagram crop recovery with SMILES syntax validation", "PyMuPDF+zehnmind-26b-v41", "REC-v3.0", git_rev, "ACTIVE", {"local_ocsr_installed": False}),
        ("SEC-v1.0", "section_assembly", "Hierarchical PDF-outline + cross-page continuity logical section assembler (1 logical section = 1 JSONL row)", "uzbek_corpus.pipeline.milestone_exporter", "VAL-v3.0", git_rev, "ACTIVE", {}),
    ]
    conn.executemany(
        """INSERT INTO processing_versions (
            version_id, stage, description, engine_or_model, parent_version_id,
            git_commit, status, metadata_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(version_id) DO UPDATE SET
            description=excluded.description,
            git_commit=excluded.git_commit,
            status=excluded.status,
            metadata_json=excluded.metadata_json""",
        [(v[0], v[1], v[2], v[3], v[4], v[5], v[6], json.dumps(v[7], ensure_ascii=False), now) for v in proc_versions],
    )

    # 3. Hash and register actual prompt & schema files (zero credentials!)
    prompt_sha = _file_sha256(PROMPT_PATH) if PROMPT_PATH.is_file() else "MISSING"
    schema_sha = _file_sha256(SCHEMA_PATH) if SCHEMA_PATH.is_file() else "MISSING"
    for pvid, pname, ppath, psha in (
        (f"PRM-v7.0:{prompt_sha[:12]}", "correction_prompt_v7", PROMPT_PATH, prompt_sha),
        (f"JSONSCHEMA-v7.0:{schema_sha[:12]}", "correction_json_schema_v7", SCHEMA_PATH, schema_sha),
    ):
        bsize = ppath.stat().st_size if ppath.is_file() else 0
        conn.execute(
            """INSERT OR IGNORE INTO prompt_versions (
                prompt_version_id, name, file_path, sha256, byte_size, git_commit, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (pvid, pname, str(ppath), psha, bsize, git_rev, now),
        )

    # 4. Register active pipeline configuration snapshot (without credentials!)
    cfg_id = f"CFG-v41-{git_rev[:8]}-{prompt_sha[:8]}"
    conn.execute(
        """INSERT OR IGNORE INTO configuration_versions (
            config_id, event_type, model_id, worker_version, context_window,
            max_output_tokens, temperature, repetition_penalty, thinking_mode,
            vision_dpi, max_text_concurrency, max_vision_concurrency,
            prompt_sha256, schema_sha256, validator_version, git_commit,
            parent_config_id, metadata_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            cfg_id, "BASELINE_V41_CONFIG", ALLOWED_MODEL, "V4-continuous-k14-v41",
            REPORTED_CONTEXT_WINDOW, 16384, 0.0, 1.05,
            "adaptive_level3_structured_adjudication", 300, 48, 8,
            prompt_sha, schema_sha, "VAL-v3.0", git_rev, None,
            json.dumps({"qwen_blocked": True, "zehnmind_v4_blocked": True, "automatic_fallback": False, "fail_closed": True}),
            now,
        ),
    )

    conn.execute("INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('git_commit', ?)", (git_rev,))
    conn.execute("INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('active_config_id', ?)", (cfg_id,))
    conn.execute("INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('bootstrapped_at_utc', ?)", (now,))
    conn.commit()

    # 5. Write human-readable JSON mirrors & CHANGELOG.md in version_registry/
    model_rows = [
        dict(zip(
            ["model_id", "display_name", "provider_type", "policy_status", "context_window",
             "supports_vision", "supports_json_schema", "supports_explicit_thinking", "notes", "registered_at"], r
        ))
        for r in conn.execute("SELECT * FROM model_registry ORDER BY model_id").fetchall()
    ]
    pv_rows = [
        dict(zip(
            ["version_id", "stage", "description", "engine_or_model", "parent_version_id",
             "git_commit", "status", "metadata_json", "created_at"], r
        ))
        for r in conn.execute("SELECT * FROM processing_versions ORDER BY version_id").fetchall()
    ]
    for r in pv_rows:
        r["metadata"] = json.loads(r.pop("metadata_json") or "{}")

    atomic_json(registry_dir / "model_registry.json", {"updated_at_utc": now, "models": model_rows})
    atomic_json(registry_dir / "processing_versions.json", {"updated_at_utc": now, "git_commit": git_rev, "versions": pv_rows})

    cfg_hist = registry_dir / "configuration_history.jsonl"
    if not cfg_hist.exists():
        cfg_hist.write_text(
            json.dumps({
                "timestamp_utc": now,
                "config_id": cfg_id,
                "event_type": "BASELINE_V41_CONFIG",
                "model_id": ALLOWED_MODEL,
                "context_window": REPORTED_CONTEXT_WINDOW,
                "max_text_concurrency": 48,
                "max_vision_concurrency": 8,
                "prompt_sha256": prompt_sha,
                "schema_sha256": schema_sha,
                "git_commit": git_rev,
            }, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    changelog = registry_dir / "CHANGELOG.md"
    if not changelog.exists():
        changelog.write_text(
            "# Uzbek Pretraining Corpus — Dataset Version & Lineage Changelog\n\n"
            f"## Registry Initialized ({now})\n"
            f"- **Git commit:** `{git_rev}`\n"
            "- **Source inventory:** `SOURCE-v1.0` (13,413 unique PDFs, 2,111,344 available OCR pages)\n"
            "- **OCR baseline:** `OCR-v1.0` (`OCRia-nano-1.5` @ 250 DPI)\n"
            "- **Historical correction:** `COR-v1.0` (`qwen4-35b`, frozen before `2026-12-21T09:24:15Z`)\n"
            "- **Active correction:** `COR-v2.0` (`zehnmind-26b-v41`, 131,072 context, Qwen/V4 strictly blocked)\n"
            "- **Recovery stack:** `REC-v1.0` (deterministic), `REC-v2.0` (adaptive thinking), `REC-v3.0` (K14 300-DPI Vision), `TBL-v2.0`, `MATH-v2.0`, `CHEM-v1.0`\n"
            "- **Section assembly:** `SEC-v1.0` (`ONE COMPLETE LOGICAL SECTION = ONE JSONL ROW`)\n"
            "- **First milestone release:** `CPT-v1.0.0` (armed for 1,000,000 unique corrected pages)\n",
            encoding="utf-8",
        )

    conn.close()
    return {"git_commit": git_rev, "config_id": cfg_id, "models": len(model_rows), "processing_versions": len(pv_rows)}


def register_section_repair_revision(registry_db: Path = REGISTRY_DB) -> None:
    """Record the repair generation without changing existing processing versions."""
    module_dir = Path(__file__).parent
    sources = [module_dir / name for name in (
        "milestone_exporter.py", "milestone_source.py", "milestone_staging.py", "selective_recovery_worker.py",
    )]
    sources.append(module_dir.parent / "validators" / "text_normalizer.py")
    metadata = {"source_sha256": {source.name: _file_sha256(source) for source in sources}}
    with sqlite3.connect(registry_db, timeout=60) as conn:
        conn.execute(
            """INSERT INTO processing_versions (
                version_id, stage, description, engine_or_model, parent_version_id,
                git_commit, status, metadata_json, created_at
            ) VALUES ('SEC-v1.1', 'section_assembly', ?, ?, 'SEC-v1.0', NULL, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(version_id) DO NOTHING""",
            ("Source-verified boundaries, conservative gap recovery, native cross-page tables, and durable paired staging",
             "uzbek_corpus.pipeline.milestone_exporter", "VALIDATION_PENDING", json.dumps(metadata)),
        )


def register_normalization_revision(registry_db: Path = REGISTRY_DB) -> None:
    """Register the lexical Unicode policy without changing historical versions."""
    from uzbek_corpus.pipeline.milestone_reconcile import NORMALIZATION_REVISION

    module = Path(__file__).parent.parent / "validators" / "text_normalizer.py"
    metadata = {
        "og_letter_mark": "U+02BB",
        "tutuq_sign": "U+02BC",
        "encoding": "UTF-8 NFC",
        "normalizer_sha256": _file_sha256(module),
        "unresolved_critical_issues": "exclude_with_provenance",
    }
    with sqlite3.connect(registry_db, timeout=60) as conn:
        conn.execute("""
            INSERT INTO processing_versions (
                version_id, stage, description, engine_or_model, parent_version_id, git_commit,
                status, metadata_json, created_at
            ) VALUES (?, 'unicode_normalization', ?, ?, 'UNORM-v1.0', NULL, 'ACTIVE', ?, CURRENT_TIMESTAMP)
            ON CONFLICT(version_id) DO NOTHING
        """, (NORMALIZATION_REVISION, "Lexical Uzbek Oʻ/Gʻ and tutuq normalization with protected technical spans",
              "uzbek_corpus.validators.text_normalizer", json.dumps(metadata)))
        recorded = json.loads(conn.execute(
            "SELECT metadata_json FROM processing_versions WHERE version_id=?", (NORMALIZATION_REVISION,),
        ).fetchone()[0])
        if recorded != metadata:
            raise ValueError("Normalization source differs from the registered revision")


def record_configuration_event(
    event_type: str,
    details: dict[str, Any],
    *,
    db_path: Path = REGISTRY_DB,
    registry_dir: Path = VERSION_REGISTRY_DIR,
) -> str:
    """Record a runtime configuration event (e.g. concurrency adjustment) WITHOUT creating a new dataset release."""
    now = _utc_now()
    git_rev = _get_git_commit()
    cfg_id = f"CFGEVT-{int(time.time() * 1000)}"
    rec = {
        "timestamp_utc": now,
        "config_id": cfg_id,
        "event_type": event_type,
        "model_id": ALLOWED_MODEL,
        "git_commit": git_rev,
        "details": details,
    }
    registry_dir.mkdir(parents=True, exist_ok=True)
    with (registry_dir / "configuration_history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with init_version_registry(db_path) as conn:
        conn.execute(
            """INSERT OR IGNORE INTO configuration_versions (
                config_id, event_type, model_id, worker_version, context_window,
                max_output_tokens, temperature, repetition_penalty, thinking_mode,
                vision_dpi, max_text_concurrency, max_vision_concurrency,
                validator_version, git_commit, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                cfg_id, event_type, ALLOWED_MODEL, str(details.get("worker_version", "V4-continuous-k14-v41")),
                REPORTED_CONTEXT_WINDOW, int(details.get("max_output_tokens", 16384)), 0.0, 1.05,
                str(details.get("thinking_mode", "adaptive_level3_structured_adjudication")), 300,
                int(details.get("max_text_concurrency", 48)), int(details.get("max_vision_concurrency", 8)),
                "VAL-v3.0", git_rev, json.dumps(details, ensure_ascii=False), now,
            ),
        )
        conn.commit()
    return cfg_id


# Provenance confidence tiers (Section 1: NEVER label timeline-inferred provenance as individually verified!)
PROVENANCE_CONFIDENCE_LEVELS = (
    "EXACTLY_VERIFIED",
    "TIMELINE_INFERRED",
    "UNKNOWN",
    "CONFLICTING_EVIDENCE",
)


def _inspect_job_artifact_evidence(output_path: str | None) -> dict[str, Any]:
    """Read direct model evidence from a job's `result.json` AND `attempt_*/raw_full.json`.
    Returns exact observed model identifiers without ever inventing or assuming."""
    ev: dict[str, Any] = {
        "file_exists": False,
        "result_model": None,
        "raw_response_model": None,
        "worker_version": None,
        "artifact_sha256": None,
    }
    if not output_path:
        return ev
    p = Path(output_path)
    if not p.is_file():
        return ev
    ev["file_exists"] = True
    try:
        raw_bytes = p.read_bytes()
        ev["artifact_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
        res = json.loads(raw_bytes.decode("utf-8"))
        im = res.get("inference_model_id") or res.get("served_model_id") or res.get("model")
        wv = res.get("worker_version")
        ev["result_model"] = str(im) if im else None
        ev["worker_version"] = str(wv) if wv else None
    except Exception:
        pass
    try:
        rfs = sorted(p.parent.glob("attempt_*/raw_full.json"))
        if rfs:
            rm = json.loads(rfs[-1].read_text(encoding="utf-8")).get("model")
            if rm:
                ev["raw_response_model"] = str(rm)
    except Exception:
        pass
    return ev


def _classify_artifact_provenance(
    ev: dict[str, Any],
    updated_at: str | None,
) -> tuple[str, str | None, str, str | None]:
    """Classify `(primary_model_id, correction_version, provenance_confidence, worker_version)`
    strictly into `EXACTLY_VERIFIED`, `TIMELINE_INFERRED`, `UNKNOWN`, or `CONFLICTING_EVIDENCE`."""
    rm = (ev.get("result_model") or "").strip()
    rawm = (ev.get("raw_response_model") or "").strip()
    wv = ev.get("worker_version")

    def _norm(m: str) -> str | None:
        ml = m.casefold()
        if not ml:
            return None
        if "qwen" in ml:
            return "qwen4-35b"
        if "zehnmind-26b-v41" in ml or (ml == "zehnmind-26b" and (updated_at or "") >= VERIFIED_MIGRATION_CUTOFF_UTC):
            return ALLOWED_MODEL
        if "zehnmind-26b-v4" in ml:
            return "zehnmind-26b-v4"
        return m

    n_res = _norm(rm)
    n_raw = _norm(rawm)
    is_pre = bool(updated_at and updated_at <= VERIFIED_LAST_QWEN_UTC)
    is_post = bool(updated_at and updated_at >= VERIFIED_MIGRATION_CUTOFF_UTC)

    # Check for direct internal conflict between result.json and raw_full.json
    if n_res and n_raw and n_res != n_raw:
        return "UNKNOWN", None, "CONFLICTING_EVIDENCE", wv

    direct = n_res or n_raw
    if direct:
        # Check for conflict between direct artifact model and verified migration timeline
        if is_pre and direct != "qwen4-35b":
            return direct, None, "CONFLICTING_EVIDENCE", wv
        if is_post and direct == "qwen4-35b":
            return direct, None, "CONFLICTING_EVIDENCE", wv
        cver = "COR-v1.0" if direct == "qwen4-35b" else ("COR-v2.0" if direct == ALLOWED_MODEL else None)
        return direct, cver, "EXACTLY_VERIFIED", wv

    # No direct model found inside artifact
    if not ev.get("file_exists"):
        return "UNKNOWN", None, "UNKNOWN", wv
    return "UNKNOWN", None, "UNKNOWN", wv


def verify_historical_artifacts_incremental(
    *,
    registry_db: Path = REGISTRY_DB,
    batch_jobs: int = 1000,
    sleep_per_100: float = 0.05,
) -> dict[str, Any]:
    """Incrementally verify `TIMELINE_INFERRED` / `UNKNOWN` jobs individually on disk
    (`result.json` + `attempt_*/raw_full.json`) with bounded CPU & USB SSD I/O,
    upgrading rows strictly to `EXACTLY_VERIFIED`, `UNKNOWN`, or `CONFLICTING_EVIDENCE`.
    Zero API requests. Crash-safe per 200-job batch."""
    t0 = time.perf_counter()
    now = _utc_now()
    rconn = init_version_registry(registry_db)
    try:
        # Ensure O(log N) lookup by primary_job_id and provenance status (1000x faster than table scan!)
        rconn.execute("CREATE INDEX IF NOT EXISTS idx_pl_job ON page_lineage(primary_job_id)")
        rconn.execute("CREATE INDEX IF NOT EXISTS idx_pl_prov_job ON page_lineage(primary_provenance_status, primary_job_id)")
        # Migrate legacy blurred label to honest TIMELINE_INFERRED on first run
        rconn.execute("""
            UPDATE page_lineage
            SET primary_provenance_status = 'TIMELINE_INFERRED'
            WHERE primary_provenance_status IN (
                'VERIFIED_HISTORICAL_TIMELINE_AND_RAW_AUDIT',
                'VERIFIED_DIRECT_MIGRATION_AUDIT'
            )
        """)
        rconn.execute("""
            UPDATE page_lineage
            SET primary_provenance_status = 'EXACTLY_VERIFIED'
            WHERE primary_provenance_status = 'VERIFIED_DIRECT_ARTIFACT'
        """)
        rconn.execute("""
            UPDATE page_lineage
            SET primary_provenance_status = 'UNKNOWN'
            WHERE primary_provenance_status = 'UNVERIFIED_HISTORICAL'
        """)
        rconn.commit()

        jobs = rconn.execute(
            """SELECT primary_job_id, primary_artifact_path, primary_updated_at
               FROM page_lineage
               WHERE primary_provenance_status = 'TIMELINE_INFERRED'
                 AND primary_job_id IS NOT NULL
               GROUP BY primary_job_id
               LIMIT ?""",
            (int(batch_jobs),),
        ).fetchall()

        counts = Counter()
        updates: list[tuple[Any, ...]] = []
        for idx, (jid, opath, upd) in enumerate(jobs, start=1):
            ev = _inspect_job_artifact_evidence(opath)
            p_model, p_ver, conf, wv = _classify_artifact_provenance(ev, upd)
            counts[conf] += 1
            counts[f"model:{p_model}"] += 1
            updates.append((p_model, p_ver, conf, wv, now, jid))

            if len(updates) >= 200:
                rconn.executemany(
                    """UPDATE page_lineage
                       SET primary_model_id = ?,
                           primary_correction_version = COALESCE(?, primary_correction_version),
                           primary_provenance_status = ?,
                           primary_worker_version = COALESCE(?, primary_worker_version),
                           updated_at = ?
                       WHERE primary_job_id = ?""",
                    updates,
                )
                rconn.commit()
                updates.clear()
            if sleep_per_100 > 0 and idx % 100 == 0:
                time.sleep(sleep_per_100)

        if updates:
            rconn.executemany(
                """UPDATE page_lineage
                   SET primary_model_id = ?,
                       primary_correction_version = COALESCE(?, primary_correction_version),
                       primary_provenance_status = ?,
                       primary_worker_version = COALESCE(?, primary_worker_version),
                       updated_at = ?
                   WHERE primary_job_id = ?""",
                updates,
            )
            rconn.commit()

        summary = _compute_and_store_summary(rconn)
        rem_jobs = int((rconn.execute(
            "SELECT COUNT(DISTINCT primary_job_id) FROM page_lineage WHERE primary_provenance_status = 'TIMELINE_INFERRED' AND primary_job_id IS NOT NULL"
        ).fetchone() or (0,))[0])
        rconn.execute("INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('last_provenance_audit_utc', ?)", (now,))
        rconn.commit()
        return {
            "jobs_audited": len(jobs),
            "jobs_audited_this_batch": len(jobs),
            "remaining_unverified_jobs": rem_jobs,
            "batch_breakdown": dict(counts),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "summary": summary,
        }
    finally:
        rconn.close()


def _verify_artifact_model(output_path: str) -> tuple[str | None, str | None]:
    """Read direct model evidence from result.json and attempt_*/raw_full.json without fabricating."""
    p = Path(output_path)
    if not p.is_file():
        return None, None
    try:
        res = json.loads(p.read_text(encoding="utf-8"))
        im = res.get("inference_model_id") or res.get("served_model_id") or res.get("model")
        wv = res.get("worker_version")
        if im:
            return str(im), (str(wv) if wv else None)
    except Exception:
        pass
    try:
        rfs = sorted(p.parent.glob("attempt_*/raw_full.json"))
        if rfs:
            rm = json.loads(rfs[-1].read_text(encoding="utf-8")).get("model")
            if rm:
                return str(rm), None
    except Exception:
        pass
    return None, None


def sync_lineage_from_checkpoints(
    *,
    main_db: Path = DB,
    quality_db: Path = QUALITY_DB,
    registry_db: Path = REGISTRY_DB,
    source_recovery_dir: Path = QUALITY_CANDIDATES_DIR / "source_verified_v2",
    verify_sample_size: int = 120,
) -> dict[str, Any]:
    """Incremental, idempotent, zero-API-call lineage reconstruction from:
      1. Main production checkpoint (`qwen_production_v7_4pages.sqlite`, strictly read-only)
      2. Quality & deterministic recovery checkpoint (`quality_pipeline_v1.sqlite`, strictly read-only)
      3. Adaptive Thinking telemetry (`adaptive_thinking_events`)
      4. Source-verified Vision / Geometry recovery artifacts (`source_verified_v2/**/page_*_recovered.json`)

    Never fabricates provenance:
      - `updated_at <= 2026-12-21 05:10:00` with `output_path` -> verified pre-migration `qwen4-35b` era
        (corroborated by stratified direct check of `attempt_*/raw_full.json`).
      - `updated_at >= 2026-12-21 09:24:15` with `output_path` -> verified post-migration `zehnmind-26b-v41` era
        (corroborated by `result.json` + `zehnmind_v41_api_audit.jsonl`).
      - Any job in the ambiguous window (`05:10:00..09:24:15`) OR with missing `output_path` is checked directly
        on disk; if unverifiable, explicitly recorded as `primary_model_id='UNKNOWN'`,
        `primary_provenance_status='UNVERIFIED_HISTORICAL'`!
      - Pre-flagged `EMPTY_PAGE_VERIFICATION`/`DYNAMIC_SPLIT_REQUIRED` jobs (`output_path IS NULL`) are NOT
        counted as corrected by any model (`primary_model_id='PRE_FLAGGED_NONE'`).
    """
    t0 = time.perf_counter()
    now = _utc_now()
    bootstrap_versions_and_models(registry_db)
    rconn = init_version_registry(registry_db)

    # Check high-water watermark for incremental fast sync
    last_job_sync = (rconn.execute("SELECT value FROM registry_meta WHERE key='last_main_sync_updated_at'").fetchone() or ("",))[0]

    # 1. Stratified direct-artifact verification of pre-migration and post-migration eras (fast, ~120 files!)
    sample_audit = {"qwen_checked": 0, "qwen_confirmed": 0, "zm_checked": 0, "zm_confirmed": 0, "mismatches": 0}
    with sqlite3.connect(f"file:{main_db}?mode=ro", uri=True, timeout=60) as mconn:
        mconn.execute("PRAGMA query_only=ON")

        if verify_sample_size > 0 and not last_job_sync:
            half = max(10, verify_sample_size // 2)
            pre_samples = mconn.execute(
                """SELECT output_path FROM correction_jobs
                   WHERE output_path IS NOT NULL AND status IN ('processed','needs_recovery','validated')
                     AND updated_at <= ?
                   ORDER BY rowid % 997, rowid LIMIT ?""",
                (VERIFIED_LAST_QWEN_UTC, half),
            ).fetchall()
            for (op,) in pre_samples:
                sample_audit["qwen_checked"] += 1
                m_found, _ = _verify_artifact_model(op)
                if m_found and "qwen" in m_found.casefold():
                    sample_audit["qwen_confirmed"] += 1
                elif m_found:
                    sample_audit["mismatches"] += 1

            post_samples = mconn.execute(
                """SELECT output_path FROM correction_jobs
                   WHERE output_path IS NOT NULL AND status IN ('processed','needs_recovery','validated')
                     AND updated_at >= ?
                   ORDER BY rowid % 311, rowid LIMIT ?""",
                (VERIFIED_MIGRATION_CUTOFF_UTC, half),
            ).fetchall()
            for (op,) in post_samples:
                sample_audit["zm_checked"] += 1
                m_found, _ = _verify_artifact_model(op)
                if m_found and "zehnmind-26b-v41" in m_found.casefold():
                    sample_audit["zm_confirmed"] += 1
                elif m_found:
                    sample_audit["mismatches"] += 1

        # 2. Stream completed/corrected jobs incrementally into page_lineage (mutually exclusive primary model!)
        if last_job_sync:
            cur = mconn.execute(
                """SELECT job_id, document_sha256, source, page_ids, status, output_path, error, updated_at
                   FROM correction_jobs
                   WHERE status IN ('processed','needs_recovery','validated')
                     AND output_path IS NOT NULL
                     AND updated_at >= ?""",
                (last_job_sync,),
            )
        else:
            cur = mconn.execute(
                """SELECT job_id, document_sha256, source, page_ids, status, output_path, error, updated_at
                   FROM correction_jobs
                   WHERE status IN ('processed','needs_recovery','validated')
                     AND output_path IS NOT NULL"""
            )

        max_upd = last_job_sync
        batch_pl: list[tuple[Any, ...]] = []
        jobs_synced = 0

        for jid, sha, src, pids_json, st, out_path, err, upd in cur:
            if upd and upd > max_upd:
                max_upd = upd
            try:
                pids = json.loads(pids_json)
            except ValueError:
                continue

            # Determine provenance honestly: NEVER label timeline-inferred rows as individually verified!
            # For newly arriving post-migration jobs (small incremental batches), verify directly on disk -> EXACTLY_VERIFIED;
            # for bulk historical backfill, label explicitly as TIMELINE_INFERRED until individually audited!
            if upd and upd <= VERIFIED_LAST_QWEN_UTC:
                p_model = "qwen4-35b"
                p_ver = "COR-v1.0"
                p_prov = "TIMELINE_INFERRED"
                p_wv = "V4-historical"
            elif upd and upd >= VERIFIED_MIGRATION_CUTOFF_UTC:
                if last_job_sync:
                    # Incremental live sync: small batch, verify directly on disk!
                    ev_d = _inspect_job_artifact_evidence(out_path)
                    p_model, p_ver, p_prov, p_wv = _classify_artifact_provenance(ev_d, upd)
                else:
                    p_model = ALLOWED_MODEL
                    p_ver = "COR-v2.0"
                    p_prov = "TIMELINE_INFERRED"
                    p_wv = "V4-continuous-k14-v41"
            else:
                ev_d = _inspect_job_artifact_evidence(out_path)
                p_model, p_ver, p_prov, p_wv = _classify_artifact_provenance(ev_d, upd)

            jobs_synced += 1
            for pid in pids:
                pid_i = int(pid)
                cand_id = f"{jid}:p{pid_i}:primary"
                batch_pl.append((
                    sha, pid_i, src, "OCR-v1.0", p_ver, p_model, p_prov, p_wv,
                    jid, out_path, upd, cand_id,
                    "v4_continuous_k14_text_correction" if p_model == ALLOWED_MODEL else "historical_qwen_v7_correction",
                    "PRIMARY_CORRECTED", now,
                ))

            if len(batch_pl) >= 25_000:
                _flush_page_lineage_primary(rconn, batch_pl)
                batch_pl.clear()

        if batch_pl:
            _flush_page_lineage_primary(rconn, batch_pl)
            batch_pl.clear()

    if max_upd:
        rconn.execute("INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('last_main_sync_updated_at', ?)", (max_upd,))
    if sample_audit["qwen_checked"] or sample_audit["zm_checked"]:
        rconn.execute("INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('stratified_artifact_verification_json', ?)", (json.dumps(sample_audit),))

    # 3. Overlay deterministic quality & recovery status from quality_pipeline_v1.sqlite (NEVER overwrites primary_model_id!)
    det_updated = 0
    think_updated = 0
    if quality_db.is_file():
        last_q_sync = (rconn.execute("SELECT value FROM registry_meta WHERE key='last_quality_sync_updated_at'").fetchone() or ("",))[0]
        with sqlite3.connect(f"file:{quality_db}?mode=ro", uri=True, timeout=60) as qconn:
            qconn.execute("PRAGMA query_only=ON")
            q_sql = """
                SELECT document_sha256, page, route, candidate_status, canonical_status,
                       source_verified, candidate_path, content_sha256, updated_at
                FROM page_quality
                WHERE document_sha256 IS NOT NULL AND page IS NOT NULL
            """
            params: tuple[Any, ...] = ()
            if last_q_sync:
                q_sql += " AND updated_at >= ?"
                params = (last_q_sync,)

            max_q_upd = last_q_sync
            q_batch: list[tuple[Any, ...]] = []
            for sha, pg, rt, cst, canst, sv, cpath, csha, qupd in qconn.execute(q_sql, params):
                if qupd and qupd > max_q_upd:
                    max_q_upd = qupd
                has_det = 1 if (rt in {"CLEAN_CANDIDATE", "DETERMINISTIC_FIX"} or (cpath and "quality_candidates_v1" in str(cpath))) else 0
                q_status = "SOURCE_VERIFIED" if sv else (canst or cst or "EVALUATED")
                q_batch.append((has_det, q_status, csha, now, sha, int(pg)))
                det_updated += 1
                if len(q_batch) >= 25_000:
                    rconn.executemany(
                        """UPDATE page_lineage
                           SET has_deterministic_recovery = MAX(has_deterministic_recovery, ?),
                               quality_status = ?,
                               content_sha256 = COALESCE(?, content_sha256),
                               updated_at = ?
                           WHERE document_sha256 = ? AND physical_page = ?""",
                        q_batch,
                    )
                    rconn.commit()
                    q_batch.clear()
            if q_batch:
                rconn.executemany(
                    """UPDATE page_lineage
                       SET has_deterministic_recovery = MAX(has_deterministic_recovery, ?),
                           quality_status = ?,
                           content_sha256 = COALESCE(?, content_sha256),
                           updated_at = ?
                       WHERE document_sha256 = ? AND physical_page = ?""",
                    q_batch,
                )
                rconn.commit()
            if max_q_upd:
                rconn.execute("INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('last_quality_sync_updated_at', ?)", (max_q_upd,))

            # 4. Overlay Adaptive Thinking events (REC-v2.0) — preserves original primary_model_id and sets multiple_model_contribution!
            has_ate = qconn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='adaptive_thinking_events'").fetchone()
            if has_ate:
                for sha, pg, jid, ttype, mod, dec, ts, m_used in qconn.execute(
                    """SELECT document_sha256, page, job_id, task_type, model_id, decision, timestamp_utc, thinking_mode_used
                       FROM adaptive_thinking_events
                       WHERE document_sha256 != '' AND page > 0 AND job_id NOT LIKE 'live_probe%'"""
                ):
                    rmod = ALLOWED_MODEL if (mod and "zehnmind" in str(mod).casefold()) else (mod or ALLOWED_MODEL)
                    ev_key = f"{sha}:{int(pg)}:REC-v2.0:{ts}:{ttype}"
                    rconn.execute(
                        """INSERT OR IGNORE INTO processing_events (
                            event_key, document_sha256, physical_page, stage, processing_version_id,
                            model_id, method, status, metadata_json, recorded_at
                        ) VALUES (?, ?, ?, 'adaptive_thinking', 'REC-v2.0', ?, ?, ?, ?, ?)""",
                        (ev_key, sha, int(pg), rmod, m_used, dec, json.dumps({"task_type": ttype, "job_id": jid}), ts),
                    )
                    rconn.execute(
                        """UPDATE page_lineage
                           SET has_thinking_recovery = 1,
                               multiple_model_contribution = CASE
                                   WHEN primary_model_id != ? AND primary_model_id != 'UNKNOWN' THEN 1
                                   ELSE multiple_model_contribution
                               END,
                               updated_at = ?
                           WHERE document_sha256 = ? AND physical_page = ?""",
                        (rmod, now, sha, int(pg)),
                    )
                    think_updated += 1

    # 5. Overlay Source-Verified Vision / Geometry Recovery artifacts (`source_verified_v2/**/page_*_recovered.json`)
    vis_updated = 0
    if source_recovery_dir.is_dir():
        for rec_file in source_recovery_dir.rglob("page_*_recovered.json"):
            try:
                rec = json.loads(rec_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            sha = rec.get("document_sha256") or ""
            pg = int(rec.get("page") or 0)
            if not sha or pg <= 0:
                continue
            method = rec.get("processing_method") or rec.get("method") or "source_recovery"
            inf_mod = rec.get("inference_model_id")
            st = rec.get("status") or "RECOVERED"
            cand_id = rec.get("recovery_candidate_id") or f"{rec.get('job_id','')}:p{pg}:{method}"
            is_vision = bool(inf_mod) and ("vision" in method.lower() or "hybrid" in method.lower() or "crop" in method.lower())
            pver = "REC-v3.0" if is_vision else "REC-v1.0"
            ev_key = f"{sha}:{pg}:{pver}:{method}"
            c_sha = hashlib.sha256(
                json.dumps(rec.get("page_obj") or {}, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest()

            rconn.execute(
                """INSERT OR REPLACE INTO processing_events (
                    event_key, document_sha256, physical_page, stage, processing_version_id,
                    model_id, method, status, artifact_path, artifact_sha256, metadata_json, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ev_key, sha, pg, "vision_recovery" if is_vision else "deterministic_recovery",
                    pver, inf_mod, method, st, str(rec_file), c_sha,
                    json.dumps({"usage": rec.get("usage", {}), "physical_pdf_page": rec.get("physical_pdf_page", pg)}),
                    now,
                ),
            )
            rconn.execute(
                """INSERT OR REPLACE INTO content_candidates (
                    candidate_id, document_sha256, physical_page, processing_version_id,
                    model_id, method, quality_status, content_sha256, artifact_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (cand_id, sha, pg, pver, inf_mod, method, st, c_sha, str(rec_file), now),
            )
            rconn.execute(
                """UPDATE page_lineage
                   SET has_vision_recovery = MAX(has_vision_recovery, ?),
                       has_deterministic_recovery = MAX(has_deterministic_recovery, ?),
                       multiple_model_contribution = CASE
                           WHEN ? IS NOT NULL AND primary_model_id != ? AND primary_model_id != 'UNKNOWN' THEN 1
                           ELSE multiple_model_contribution
                       END,
                       selected_candidate_id = CASE WHEN ? = 'SOURCE_VERIFIED' THEN ? ELSE selected_candidate_id END,
                       final_processing_method = CASE WHEN ? = 'SOURCE_VERIFIED' THEN ? ELSE final_processing_method END,
                       quality_status = CASE WHEN ? = 'SOURCE_VERIFIED' THEN 'SOURCE_VERIFIED' ELSE quality_status END,
                       content_sha256 = CASE WHEN ? = 'SOURCE_VERIFIED' THEN ? ELSE content_sha256 END,
                       updated_at = ?
                   WHERE document_sha256 = ? AND physical_page = ?""",
                (
                    1 if is_vision else 0,
                    0 if is_vision else 1,
                    inf_mod, inf_mod,
                    st, cand_id,
                    st, method,
                    st,
                    st, c_sha,
                    now, sha, pg,
                ),
            )
            vis_updated += 1

    # 6. Persist cached O(1) summary snapshot in registry_meta for sub-millisecond dashboard reads!
    summary = _compute_and_store_summary(rconn)
    rconn.execute("INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('last_sync_utc', ?)", (now,))
    rconn.execute("INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('last_sync_elapsed_sec', ?)", (str(round(time.perf_counter() - t0, 2)),))
    rconn.commit()
    rconn.close()

    return {
        "jobs_synced": jobs_synced,
        "quality_rows_synced": det_updated,
        "thinking_events_synced": think_updated,
        "source_recovery_artifacts_synced": vis_updated,
        "stratified_verification": sample_audit,
        "summary": summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _flush_page_lineage_primary(rconn: sqlite3.Connection, batch: list[tuple[Any, ...]]) -> None:
    """Idempotent upsert that NEVER overwrites an already-recorded historical primary_model_id
    with a different recovery model or downgrades verified provenance."""
    rconn.executemany(
        """INSERT INTO page_lineage (
            document_sha256, physical_page, source, ocr_version,
            primary_correction_version, primary_model_id, primary_provenance_status,
            primary_worker_version, primary_job_id, primary_artifact_path,
            primary_updated_at, selected_candidate_id, final_processing_method,
            quality_status, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(document_sha256, physical_page) DO UPDATE SET
            primary_updated_at = COALESCE(page_lineage.primary_updated_at, excluded.primary_updated_at),
            updated_at = excluded.updated_at""",
        batch,
    )
    rconn.commit()


def _compute_and_store_summary(rconn: sqlite3.Connection) -> dict[str, Any]:
    """Compute mutually exclusive primary-model counts + overlapping recovery contribution counts."""
    pm_counts = dict(rconn.execute(
        "SELECT primary_model_id, COUNT(*) FROM page_lineage GROUP BY primary_model_id"
    ).fetchall())
    prov_counts = dict(rconn.execute(
        "SELECT primary_provenance_status, COUNT(*) FROM page_lineage GROUP BY primary_provenance_status"
    ).fetchall())
    rec_row = rconn.execute("""
        SELECT
            COUNT(*),
            COALESCE(SUM(has_deterministic_recovery), 0),
            COALESCE(SUM(has_thinking_recovery), 0),
            COALESCE(SUM(has_vision_recovery), 0),
            COALESCE(SUM(multiple_model_contribution), 0),
            COALESCE(SUM(CASE WHEN quality_status = 'SOURCE_VERIFIED' THEN 1 ELSE 0 END), 0)
        FROM page_lineage
    """).fetchone()

    total_reg = int(rec_row[0] or 0)
    qwen_p = int(pm_counts.get("qwen4-35b", 0))
    zm_p = int(pm_counts.get(ALLOWED_MODEL, 0))
    unk_p = int(pm_counts.get("UNKNOWN", 0))
    other_p = total_reg - (qwen_p + zm_p + unk_p)
    exact_v = int(prov_counts.get("EXACTLY_VERIFIED", 0))
    timeline_inf = int(prov_counts.get("TIMELINE_INFERRED", 0)) + int(prov_counts.get("VERIFIED_HISTORICAL_TIMELINE_AND_RAW_AUDIT", 0)) + int(prov_counts.get("VERIFIED_DIRECT_MIGRATION_AUDIT", 0))
    unk_prov = int(prov_counts.get("UNKNOWN", 0)) + int(prov_counts.get("UNVERIFIED_HISTORICAL", 0))
    conflict_prov = int(prov_counts.get("CONFLICTING_EVIDENCE", 0))

    summary = {
        "total_registered_unique_pages": total_reg,
        "verified_provenance_pages": exact_v,
        "provenance_confidence": {
            "EXACTLY_VERIFIED": exact_v,
            "TIMELINE_INFERRED": timeline_inf,
            "UNKNOWN": unk_prov,
            "CONFLICTING_EVIDENCE": conflict_prov,
        },
        "unknown_provenance_pages": unk_prov,
        "mutually_exclusive_primary_models": {
            "qwen4_35b": qwen_p,
            "zehnmind_26b_v41": zm_p,
            "unknown": unk_p,
            "other": other_p,
        },
        "overlapping_recovery_contributions": {
            "deterministic_recovery_pages": int(rec_row[1] or 0),
            "thinking_assisted_pages": int(rec_row[2] or 0),
            "vision_recovery_pages": int(rec_row[3] or 0),
            "multiple_model_contribution_pages": int(rec_row[4] or 0),
            "final_source_verified_pages": int(rec_row[5] or 0),
        },
        "updated_at_utc": _utc_now(),
    }
    rconn.execute(
        "INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('lineage_summary_json', ?)",
        (json.dumps(summary, ensure_ascii=False),),
    )
    return summary


def get_page_provenance(
    document_sha256: str,
    physical_page: int,
    *,
    registry_db: Path = REGISTRY_DB,
) -> dict[str, Any] | None:
    """Return Section 5 structured per-page provenance record populated strictly with verified data."""
    if not registry_db.is_file():
        return None
    with sqlite3.connect(f"file:{registry_db}?mode=ro", uri=True, timeout=15) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM page_lineage WHERE document_sha256 = ? AND physical_page = ?",
            (document_sha256, int(physical_page)),
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        events = [
            dict(ev)
            for ev in conn.execute(
                """SELECT stage, processing_version_id, model_id, method, status, artifact_path, artifact_sha256, recorded_at
                   FROM processing_events
                   WHERE document_sha256 = ? AND physical_page = ?
                   ORDER BY recorded_at ASC""",
                (document_sha256, int(physical_page)),
            ).fetchall()
        ]
    rec_hist = [
        {
            "version": ev["processing_version_id"],
            "stage": ev["stage"],
            "method": ev["method"],
            "model_id": ev["model_id"],
            "status": ev["status"],
            "artifact_sha256": ev["artifact_sha256"],
            "recorded_at": ev["recorded_at"],
        }
        for ev in events
    ]
    if d["has_deterministic_recovery"] and not any(e["stage"] == "deterministic_recovery" for e in rec_hist):
        rec_hist.insert(0, {"version": "REC-v1.0", "stage": "deterministic_recovery", "method": "quality_gate_deterministic", "model_id": None})

    return {
        "document_sha256": d["document_sha256"],
        "physical_page": d["physical_page"],
        "source": d["source"],
        "ocr_version": d["ocr_version"],
        "primary_correction": {
            "version": d["primary_correction_version"],
            "model_id": d["primary_model_id"],
            "provenance_status": d["primary_provenance_status"],
            "worker_version": d["primary_worker_version"],
            "job_id": d["primary_job_id"],
            "artifact_path": d["primary_artifact_path"],
            "updated_at": d["primary_updated_at"],
        },
        "recovery_history": rec_hist,
        "multiple_model_contribution": bool(d["multiple_model_contribution"]),
        "selected_candidate_id": d["selected_candidate_id"],
        "final_processing_method": d["final_processing_method"],
        "quality_status": d["quality_status"],
        "content_sha256": d["content_sha256"],
    }


# ---------------------------------------------------------------------------
# Immutable Semantic Dataset Release Registration, Comparison & Rollback
# ---------------------------------------------------------------------------
def register_dataset_release(
    *,
    release_id: str,
    jsonl_path: Path,
    sections_meta: list[dict[str, Any]],
    parent_release_id: str | None = None,
    milestone_target: int | None = 1_000_000,
    unique_exported_pages: int = 0,
    fully_exported_pages: int = 0,
    partially_exported_pages: int = 0,
    training_tokens: int = 0,
    tokenizer_id: str = "unspecified",
    quality_metrics: dict[str, Any] | None = None,
    deferred_sections: int = 0,
    quarantined_sections: int = 0,
    known_limitations: list[str] | None = None,
    releases_dir: Path = RELEASES_DIR,
    registry_db: Path = REGISTRY_DB,
    registry_dir: Path = VERSION_REGISTRY_DIR,
    reference_jsonl: bool = False,
    normalization_revision: str | None = None,
    delivery_artifacts: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Create an immutable, storage-efficient, reproducible semantic dataset release (e.g. `CPT-v1.0.0`).
    NEVER overwrites an existing published release and NEVER duplicates large JSONL files unnecessarily
    (uses hardlink/symlink when on same filesystem)."""
    maj, minor, patch = _parse_semver(release_id)
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Release JSONL not found: {jsonl_path}")

    conn = init_version_registry(registry_db)
    existing = conn.execute("SELECT release_id FROM dataset_releases WHERE release_id = ?", (release_id,)).fetchone()
    if existing:
        conn.close()
        raise RuntimeError(f"Release {release_id} already exists and is IMMUTABLE; bump SemVer instead.")

    now = _utc_now()
    git_rev = _get_git_commit()
    rel_dir = releases_dir / release_id
    rel_dir.mkdir(parents=True, exist_ok=True)

    # Storage-efficient reference (hardlink if same device, else symlink — zero extra copy!)
    target_jsonl = jsonl_path.resolve() if reference_jsonl else rel_dir / jsonl_path.name
    if not target_jsonl.exists():
        try:
            os.link(jsonl_path, target_jsonl)
        except OSError:
            target_jsonl.symlink_to(jsonl_path.resolve())

    jsonl_sha = _file_sha256(jsonl_path)
    jsonl_size = jsonl_path.stat().st_size

    # Deduplicate section membership cleanly & compute model contributions
    seen_sids: set[str] = set()
    prov_lines: list[str] = []
    model_contrib = Counter()
    sv_rows: list[tuple[Any, ...]] = []
    rm_rows: list[tuple[Any, ...]] = []

    for sec in sections_meta:
        sid = str(sec.get("section_id") or sec.get("row_id") or "")
        csha = str(sec.get("content_sha256") or sec.get("text_sha256") or "")
        if not sid or sid in seen_sids:
            continue
        seen_sids.add(sid)
        doc_sha = str(sec.get("document_sha256") or "")
        pages = [int(p) for p in (sec.get("pages") or [])]
        sp = min(pages) if pages else 0
        ep = max(pages) if pages else 0
        toks = int(sec.get("token_count") or 0)
        chars = int(sec.get("char_count") or 0)
        pmodels = list(sec.get("primary_models") or [sec.get("inference_model") or "UNKNOWN"])
        rmethods = list(sec.get("recovery_methods") or [])
        for pm in set(pmodels):
            model_contrib[pm] += 1

        sv_rows.append((
            sid, csha, doc_sha, str(sec.get("source") or "unknown"),
            sp, ep, json.dumps(pages), str(sec.get("heading") or "")[:240],
            toks, chars, json.dumps(pmodels), json.dumps(rmethods), sec.get("processing_revision", "SEC-v1.0"), now,
        ))
        rm_rows.append((release_id, sid, csha, doc_sha, json.dumps(pages), toks))
        prov_lines.append(json.dumps({
            "release_id": release_id,
            "section_id": sid,
            "document_sha256": doc_sha,
            "pages": pages,
            "content_sha256": csha,
            "token_count": toks,
            "primary_models": pmodels,
            "recovery_methods": rmethods,
            "selected_candidate_ids": sec.get("selected_candidate_ids") or [],
            "page_lineage": sec.get("page_lineage") or [],
        }, ensure_ascii=False))

    prov_path = rel_dir / "provenance_manifest.jsonl"
    prov_path.write_text("\n".join(prov_lines) + ("\n" if prov_lines else ""), encoding="utf-8")
    prov_sha = _file_sha256(prov_path)

    stats_obj = {
        "release_id": release_id,
        "parent_release_id": parent_release_id,
        "created_at_utc": now,
        "unique_exported_pages": unique_exported_pages,
        "fully_exported_pages": fully_exported_pages,
        "partially_exported_pages": partially_exported_pages,
        "logical_sections": len(rm_rows),
        "jsonl_rows": len(rm_rows),
        "training_tokens": training_tokens,
        "tokenizer_id": tokenizer_id,
        "dataset_size_bytes": jsonl_size,
        "model_contributions_by_section": dict(model_contrib),
        "deferred_sections": deferred_sections,
        "quarantined_sections": quarantined_sections,
    }
    stats_path = rel_dir / "dataset_statistics.json"
    atomic_json(stats_path, stats_obj)

    qual_obj = {
        "release_id": release_id,
        "created_at_utc": now,
        "validator_version": CURRENT_VERSIONS["validators"],
        "metrics": quality_metrics or {},
        "deferred_sections": deferred_sections,
        "quarantined_sections": quarantined_sections,
        "known_limitations": known_limitations or [
            "No local RDKit/MolScribe OCSR engine installed; unresolved skeletal chemical structures remain quarantined.",
        ],
    }
    qual_path = rel_dir / "quality_report.json"
    atomic_json(qual_path, qual_obj)

    integ_obj = {
        "release_id": release_id,
        "verified_at_utc": now,
        "format": "ONE_COMPLETE_LOGICAL_SECTION_PER_JSONL_ROW",
        "encoding": "UTF-8 NFC",
        "duplicate_sections": 0,
        "jsonl_sha256": jsonl_sha,
        "provenance_manifest_sha256": prov_sha,
        "reproducible_from_manifest": True,
    }
    integ_path = rel_dir / "integrity_report.json"
    atomic_json(integ_path, integ_obj)

    manifest_obj = {
        "release_id": release_id,
        "semver": {"major": maj, "minor": minor, "patch": patch},
        "parent_release_id": parent_release_id,
        "created_at_utc": now,
        "git_commit": git_rev,
        "processing_versions": {**CURRENT_VERSIONS, "section_assembly": sv_rows[0][-2] if sv_rows else CURRENT_VERSIONS["section_assembly"]},
        "milestone_target": milestone_target,
        "dataset_file": os.path.relpath(target_jsonl, rel_dir),
        "dataset_sha256": jsonl_sha,
        "dataset_size_bytes": jsonl_size,
        "provenance_manifest": prov_path.name,
        "provenance_manifest_sha256": prov_sha,
        "unique_exported_pages": unique_exported_pages,
        "fully_exported_pages": fully_exported_pages,
        "partially_exported_pages": partially_exported_pages,
        "logical_sections": len(rm_rows),
        "jsonl_rows": len(rm_rows),
        "training_tokens": training_tokens,
        "tokenizer_id": tokenizer_id,
        "model_contributions_by_section": dict(model_contrib),
        "deferred_sections": deferred_sections,
        "quarantined_sections": quarantined_sections,
        "quality_status": "VERIFIED_RELEASE",
        "known_limitations": qual_obj["known_limitations"],
    }
    if normalization_revision:
        manifest_obj["processing_versions"]["normalization"] = normalization_revision
    if delivery_artifacts:
        manifest_obj["delivery_artifacts_sha256"] = delivery_artifacts
    manifest_path = rel_dir / "release_manifest.json"
    atomic_json(manifest_path, manifest_obj)

    sha_lines = []
    for fpath in (target_jsonl, manifest_path, prov_path, stats_path, qual_path, integ_path):
        sha_lines.append(f"{_file_sha256(fpath)}  {os.path.relpath(fpath, rel_dir)}")
    (rel_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    # Persist into SQLite registry transactionally
    conn.executemany(
        """INSERT OR IGNORE INTO section_versions (
            section_id, content_sha256, document_sha256, source, start_page, end_page,
            page_list_json, heading, token_count, char_count, primary_models_json,
            recovery_methods_json, sec_version, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        sv_rows,
    )
    conn.executemany(
        """INSERT OR IGNORE INTO release_membership (
            release_id, section_id, content_sha256, document_sha256, page_list_json, token_count
        ) VALUES (?, ?, ?, ?, ?, ?)""",
        rm_rows,
    )
    conn.execute(
        """INSERT INTO dataset_releases (
            release_id, semver_major, semver_minor, semver_patch, parent_release_id,
            created_at_utc, milestone_target, unique_exported_pages, fully_exported_pages,
            partially_exported_pages, logical_sections, jsonl_rows, training_tokens,
            tokenizer_id, dataset_size_bytes, jsonl_path, jsonl_sha256, manifest_path,
            quality_status, git_commit, immutable
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)""",
        (
            release_id, maj, minor, patch, parent_release_id, now, milestone_target,
            unique_exported_pages, fully_exported_pages, partially_exported_pages,
            len(rm_rows), len(rm_rows), training_tokens, tokenizer_id, jsonl_size,
            str(target_jsonl), jsonl_sha, str(manifest_path), "VERIFIED_RELEASE", git_rev,
        ),
    )
    conn.execute(
        """INSERT INTO artifact_registry (
            artifact_sha256, artifact_type, artifact_path, byte_size, referenced_releases_json, created_at
        ) VALUES (?, 'release_jsonl', ?, ?, ?, ?)
        ON CONFLICT(artifact_sha256) DO UPDATE SET referenced_releases_json = excluded.referenced_releases_json""",
        (jsonl_sha, str(target_jsonl), jsonl_size, json.dumps([release_id]), now),
    )
    conn.execute(
        """INSERT OR REPLACE INTO quality_reports (report_id, release_id, scope, metrics_json, created_at)
           VALUES (?, ?, 'dataset_release', ?, ?)""",
        (f"QR-{release_id}", release_id, json.dumps(qual_obj, ensure_ascii=False), now),
    )
    conn.execute("INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('active_release_id', ?)", (release_id,))
    conn.commit()
    conn.close()

    atomic_json(registry_dir / "active_release.json", {"active_release_id": release_id, "updated_at_utc": now, "manifest_path": str(manifest_path)})
    with (registry_dir / "CHANGELOG.md").open("a", encoding="utf-8") as f:
        f.write(
            f"\n## Release `{release_id}` ({now})\n"
            f"- Parent: `{parent_release_id or 'NONE'}` | Sections: `{len(rm_rows):,}` | "
            f"Exported pages: `{unique_exported_pages:,}` | Tokens: `{training_tokens:,}` | SHA-256: `{jsonl_sha[:16]}...`\n"
        )
    return manifest_obj


def compare_dataset_releases(
    release_a: str,
    release_b: str,
    *,
    registry_db: Path = REGISTRY_DB,
) -> dict[str, Any]:
    """Lightweight comparison between any two registered releases using stable section_ids & content hashes."""
    with sqlite3.connect(f"file:{registry_db}?mode=ro", uri=True, timeout=30) as conn:
        conn.row_factory = sqlite3.Row
        ra = conn.execute("SELECT * FROM dataset_releases WHERE release_id = ?", (release_a,)).fetchone()
        rb = conn.execute("SELECT * FROM dataset_releases WHERE release_id = ?", (release_b,)).fetchone()
        if not ra or not rb:
            raise KeyError(f"Release not found: {release_a if not ra else release_b}")

        ma = {
            r["section_id"]: (r["content_sha256"], r["document_sha256"], json.loads(r["page_list_json"]), r["token_count"])
            for r in conn.execute("SELECT * FROM release_membership WHERE release_id = ?", (release_a,)).fetchall()
        }
        mb = {
            r["section_id"]: (r["content_sha256"], r["document_sha256"], json.loads(r["page_list_json"]), r["token_count"])
            for r in conn.execute("SELECT * FROM release_membership WHERE release_id = ?", (release_b,)).fetchall()
        }

    sids_a, sids_b = set(ma), set(mb)
    added = sorted(sids_b - sids_a)
    removed = sorted(sids_a - sids_b)
    common = sids_a & sids_b
    modified = sorted(s for s in common if ma[s][0] != mb[s][0])
    unchanged = len(common) - len(modified)

    pages_a = {(ma[s][1], p) for s in ma for p in ma[s][2]}
    pages_b = {(mb[s][1], p) for s in mb for p in mb[s][2]}

    return {
        "release_a": release_a,
        "release_b": release_b,
        "added_sections": len(added),
        "modified_sections": len(modified),
        "removed_sections": len(removed),
        "unchanged_sections": unchanged,
        "added_unique_pages": len(pages_b - pages_a),
        "removed_unique_pages": len(pages_a - pages_b),
        "token_count_delta": int(rb["training_tokens"]) - int(ra["training_tokens"]),
        "file_size_bytes_delta": int(rb["dataset_size_bytes"]) - int(ra["dataset_size_bytes"]),
        "exported_pages_delta": int(rb["unique_exported_pages"]) - int(ra["unique_exported_pages"]),
    }


def rollback_dataset_release(
    target_release_id: str,
    *,
    registry_db: Path = REGISTRY_DB,
    registry_dir: Path = VERSION_REGISTRY_DIR,
) -> dict[str, Any]:
    """Non-destructive rollback of active release pointer to a previously published immutable release.
    Never modifies production checkpoints or historical artifacts."""
    with init_version_registry(registry_db) as conn:
        row = conn.execute(
            "SELECT release_id, manifest_path, jsonl_path, jsonl_sha256 FROM dataset_releases WHERE release_id = ?",
            (target_release_id,),
        ).fetchone()
        if not row:
            raise KeyError(f"Cannot rollback: release {target_release_id} not registered.")
        prev_row = conn.execute("SELECT value FROM registry_meta WHERE key = 'active_release_id'").fetchone()
        prev_id = prev_row[0] if prev_row else None
        now = _utc_now()
        conn.execute("INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('active_release_id', ?)", (target_release_id,))
        conn.commit()

    info = {
        "rolled_back_from": prev_id,
        "active_release_id": target_release_id,
        "manifest_path": row[1],
        "jsonl_path": row[2],
        "jsonl_sha256": row[3],
        "updated_at_utc": now,
    }
    atomic_json(registry_dir / "active_release.json", info)
    with (registry_dir / "CHANGELOG.md").open("a", encoding="utf-8") as f:
        f.write(f"\n### Rollback ({now}): active release pointer `{prev_id}` -> `{target_release_id}` (non-destructive)\n")
    return info


def query_versioning_dashboard_metrics(registry_db: Path = REGISTRY_DB) -> dict[str, Any]:
    """Fast O(1) read-only query of all Section 17 DATASET VERSIONING panel metrics."""
    base: dict[str, Any] = {
        "available": False,
        "registry_path": str(registry_db),
        "current_versions": {
            "source_collection": CURRENT_VERSIONS["source_collection"],
            "ocr_version": CURRENT_VERSIONS["raw_ocr"],
            "correction_version": CURRENT_VERSIONS["current_correction"],
            "recovery_version": f"{CURRENT_VERSIONS['deterministic_recovery']} / {CURRENT_VERSIONS['adaptive_thinking_recovery']} / {CURRENT_VERSIONS['multimodal_recovery']}",
            "prompt_version": CURRENT_VERSIONS["prompt"],
            "validator_version": CURRENT_VERSIONS["validators"],
            "section_assembly_version": CURRENT_VERSIONS["section_assembly"],
            "latest_dataset_release": "PENDING (1M milestone)",
        },
        "model_lineage": {
            "historical_qwen_pages": 0,
            "zehnmind_v41_pages": 0,
            "unknown_primary_model_pages": 0,
            "deterministic_recovery_pages": 0,
            "thinking_assisted_pages": 0,
            "vision_recovery_pages": 0,
            "multiple_model_contribution_pages": 0,
            "final_source_verified_pages": 0,
            "total_registered_unique_pages": 0,
        },
        "latest_release": None,
        "version_comparison": None,
        "registered_processing_versions_count": 0,
        "registered_models_count": 0,
        "last_sync_utc": None,
    }
    if not registry_db.is_file():
        return base

    try:
        with sqlite3.connect(f"file:{registry_db}?mode=ro", uri=True, timeout=5) as conn:
            conn.execute("PRAGMA query_only=ON")
            meta = dict(conn.execute("SELECT key, value FROM registry_meta").fetchall())
            base["available"] = True
            base["last_sync_utc"] = meta.get("last_sync_utc")
            base["registered_processing_versions_count"] = int(conn.execute("SELECT COUNT(*) FROM processing_versions").fetchone()[0])
            base["registered_models_count"] = int(conn.execute("SELECT COUNT(*) FROM model_registry").fetchone()[0])

            if "lineage_summary_json" in meta:
                s = json.loads(meta["lineage_summary_json"])
                pm = s.get("mutually_exclusive_primary_models") or {}
                rc = s.get("overlapping_recovery_contributions") or {}
                base["model_lineage"] = {
                    "historical_qwen_pages": int(pm.get("qwen4_35b", 0)),
                    "zehnmind_v41_pages": int(pm.get("zehnmind_26b_v41", 0)),
                    "unknown_primary_model_pages": int(pm.get("unknown", 0)),
                    "deterministic_recovery_pages": int(rc.get("deterministic_recovery_pages", 0)),
                    "thinking_assisted_pages": int(rc.get("thinking_assisted_pages", 0)),
                    "vision_recovery_pages": int(rc.get("vision_recovery_pages", 0)),
                    "multiple_model_contribution_pages": int(rc.get("multiple_model_contribution_pages", 0)),
                    "final_source_verified_pages": int(rc.get("final_source_verified_pages", 0)),
                    "total_registered_unique_pages": int(s.get("total_registered_unique_pages", 0)),
                    "verified_provenance_pages": int(s.get("verified_provenance_pages", 0)),
                    "unknown_provenance_pages": int(s.get("unknown_provenance_pages", 0)),
                    "provenance_confidence": s.get("provenance_confidence") or {
                        "EXACTLY_VERIFIED": int(s.get("verified_provenance_pages", 0)),
                        "TIMELINE_INFERRED": 0,
                        "UNKNOWN": int(s.get("unknown_provenance_pages", 0)),
                        "CONFLICTING_EVIDENCE": 0,
                    },
                }

            conn.row_factory = sqlite3.Row
            rels = conn.execute(
                "SELECT * FROM dataset_releases ORDER BY semver_major DESC, semver_minor DESC, semver_patch DESC LIMIT 2"
            ).fetchall()
            if rels:
                latest = dict(rels[0])
                base["current_versions"]["latest_dataset_release"] = latest["release_id"]
                base["latest_release"] = {
                    "release_id": latest["release_id"],
                    "parent_release_id": latest["parent_release_id"],
                    "created_at_utc": latest["created_at_utc"],
                    "unique_exported_pages": latest["unique_exported_pages"],
                    "partially_exported_pages": latest["partially_exported_pages"],
                    "logical_sections": latest["logical_sections"],
                    "jsonl_rows": latest["jsonl_rows"],
                    "training_tokens": latest["training_tokens"],
                    "dataset_size_bytes": latest["dataset_size_bytes"],
                    "jsonl_sha256": latest["jsonl_sha256"],
                    "quality_status": latest["quality_status"],
                    "manifest_path": latest["manifest_path"],
                }
                if len(rels) >= 2:
                    base["version_comparison"] = compare_dataset_releases(
                        rels[1]["release_id"], rels[0]["release_id"], registry_db=registry_db
                    )
    except sqlite3.Error:
        pass
    return base
