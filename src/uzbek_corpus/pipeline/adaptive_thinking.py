"""Adaptive 3-Level Model Thinking & Source-Aware Adjudication Engine (ZehnMind V4.1 ONLY).

Implements a hybrid decision-making architecture:
  - LEVEL 1 (Deterministic Fast Path): Zero model tokens for unambiguous Unicode,
    apostrophe, artifact, escaping, and structural repairs.
  - LEVEL 2 (Contextual Model Correction): Normal ZehnMind-26B V4.1 inference
    (thinking OFF) for linguistic/contextual OCR errors, Cyrillic/mixed-script
    repair, and paragraph/sentence restoration.
  - LEVEL 3 (Adaptive Thinking & Source-Aware Adjudication): Bounded reasoning
    strictly via `zehnmind-26b-v41` for genuinely complex cases (corrupted math,
    chemical structures, multi-level/borderless tables, mixed layouts, ambiguous
    section boundaries, conflicting candidates, missing content, and unexpected
    error patterns not covered by hardcoded validators).

CRITICAL INVARIANTS:
  - AUTHORIZED_MODEL: `zehnmind-26b-v41` ONLY (ZERO Qwen, ZERO ZehnMind V4, NO fallback).
  - Every outgoing payload passes `validate_outgoing_payload()` before HTTP transmission.
  - Model decisions NEVER bypass independent quality validation or export guards.
  - Never fabricates thinking-mode capability or reasoning token counts.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jsonschema

from uzbek_corpus.config import (
    ALLOWED_MODEL,
    API_AUDIT_PATH,
    QUALITY_DB,
    REPORTED_CONTEXT_WINDOW,
    load_api_config,
)
from uzbek_corpus.model_guard import validate_model, validate_outgoing_payload
from uzbek_corpus.qwen_client import _append_inference_audit, get_session, has_true_degeneration_loop
from uzbek_corpus.validators.chemical_validator import evaluate_chemical_integrity
from uzbek_corpus.validators.engineering_validator import evaluate_engineering_integrity
from uzbek_corpus.validators.scientific_validator import evaluate_scientific_integrity
from uzbek_corpus.validators.table_validator import validate_table
from uzbek_corpus.validators.text_normalizer import detect_corruption, validate_latex_formulas

THINKING_TELEMETRY_LOG = API_AUDIT_PATH.parent / "adaptive_thinking_telemetry.jsonl"
_LOG_LOCK = threading.Lock()
_CAP_LOCK = threading.Lock()
_CACHED_CAPABILITIES: dict[str, Any] | None = None

# Supported compact decision taxonomy (Requirement 5)
SUPPORTED_DECISIONS = (
    "ACCEPT_CANDIDATE",
    "DETERMINISTIC_REPAIR",
    "TEXT_RECOVERY",
    "VISION_RECOVERY",
    "RECLASSIFY_BLOCK",
    "RECONSTRUCT_TABLE",
    "RECONSTRUCT_READING_ORDER",
    "RECONCILE_SECTION",
    "DEFER",
    "QUARANTINE",
)

REQUIRED_EVIDENCE_ENUM = (
    "NONE",
    "NEIGHBORING_CONTEXT",
    "NATIVE_PDF_TEXT",
    "ORIGINAL_PDF_REGION",
    "MULTIPAGE_OUTLINE",
    "EXTERNAL_OCSR",
)

# Task-dependent adaptive token budgets (Requirement 7 — never a fixed bloated budget)
TASK_REASONING_BUDGETS: dict[str, dict[str, int]] = {
    "semantic_repair": {"max_tokens": 1024, "reasoning_hint": 320},
    "section_boundary": {"max_tokens": 512, "reasoning_hint": 192},
    "candidate_adjudication": {"max_tokens": 768, "reasoning_hint": 256},
    "unknown_corruption": {"max_tokens": 768, "reasoning_hint": 256},
    "mixed_layout": {"max_tokens": 1024, "reasoning_hint": 320},
    "table_reconstruction": {"max_tokens": 1024, "reasoning_hint": 384},
    "formula_recovery": {"max_tokens": 1024, "reasoning_hint": 384},
    "chemical_structure": {"max_tokens": 1024, "reasoning_hint": 384},
    "scientific_integrity": {"max_tokens": 1024, "reasoning_hint": 384},
    "cross_page_continuity": {"max_tokens": 640, "reasoning_hint": 224},
}

# Level classification reason groups
LEVEL3_COMPLEX_REASONS = {
    # Mathematical & scientific
    "NEEDS_FORMULA_RECOVERY", "INCOMPLETE_LATEX_FRAC", "UNBALANCED_MATH_BRACES",
    "UNBALANCED_DISPLAY_MATH", "UNBALANCED_INLINE_MATH", "UNBALANCED_LEFT_RIGHT",
    "CORRUPTED_MATH_OPERATOR", "CORRUPTED_FORMULA_SYMBOLS", "SYMBOL_FONT_PUA_MATH",
    "BROKEN_EQUATION_CHAIN", "UNDELIMITED_LATEX_IN_PROSE", "MEASUREMENT_UNIT_CORRUPTION",
    "TEMPERATURE_DEGREE_CORRUPTION", "SCIENTIFIC_NOTATION_CORRUPTION",
    "CHEMICAL_FORMULA_CORRUPTION", "EXERCISE_CONTENT_INCOMPLETE",
    "EQUATION_NUMBER_MISSING", "CONTENT_COMPLETENESS_LOSS",
    # Chemical structures
    "FRAGMENTED_MOLECULAR_STRUCTURE", "MISCLASSIFIED_CHEMICAL_LABEL",
    "INVALID_SMILES_SYNTAX", "MALFORMED_CHEMICAL_FORMULA_TYPO",
    # Tables (multi-level, merged, borderless, prose-contaminated)
    "MARKDOWN_TABLE_REVIEW", "NEEDS_TABLE_RECOVERY", "TABLE_MERGED_CELL_REVIEW",
    "TABLE_MISSING_CELLS_REVIEW", "TABLE_ROW_ALIGNMENT_REVIEW", "TABLE_HEADER_SPLIT_ERROR",
    "TABLE_MISPLACED_CELL_COLUMN", "PROBABLE_MISSED_TABLE", "BORDERLESS_TABLE_DETECTED",
    "PARALLEL_QA_INTERLEAVED", "TABLE_PROSE_CONTAMINATION_UNPIPED",
    "TABLE_PROSE_CONTAMINATION_TRAILING", "MALFORMED_ENGINEERING_TABLE",
    # Layout, reading order, section & candidate conflicts
    "READING_ORDER_REVIEW", "HORIZONTAL_COLUMN_MERGE_REVIEW",
    "MIXED_LAYOUT_READING_ORDER_CORRUPTION", "CANDIDATE_CONFLICT",
    "NUMERICAL_CONSISTENCY_CONFLICT", "AMBIGUOUS_SECTION_BOUNDARY",
    "CONTINUITY_MISMATCH", "LENGTH_RATIO_REVIEW", "NUMBER_REVIEW",
    "UNKNOWN_CORRUPTION_ANOMALY",
}

LEVEL2_CONTEXTUAL_REASONS = {
    "NEEDS_CONTEXT", "NEEDS_ENCODING_RECOVERY", "CONTEXTUAL_MIXED_SCRIPT_REVIEW",
    "INTRA_WORD_MIXED_SCRIPT", "CYRILLIC_CASE_CORRUPTION_REVIEW",
    "UZBEK_CYRILLIC_CORRUPTION", "INCOMPLETE_SENTENCE_START",
    "INCOMPLETE", "MOJIBAKE_CORRUPTION",
}

DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "decision": {"type": "string", "enum": list(SUPPORTED_DECISIONS)},
        "error_types": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 12,
        },
        "selected_candidate": {
            "type": ["string", "null"],
            "enum": ["primary", "deterministic", "native_pdf", "previous_recovery", None],
        },
        "required_evidence": {"type": "string", "enum": list(REQUIRED_EVIDENCE_ENUM)},
        "source_evidence_sufficient": {"type": "boolean"},
        "reason_summary": {"type": "string", "maxLength": 400},
        "remaining_uncertainty": {"type": "boolean"},
    },
    "required": [
        "decision",
        "error_types",
        "selected_candidate",
        "required_evidence",
        "source_evidence_sufficient",
        "reason_summary",
        "remaining_uncertainty",
    ],
}

SECTION_BOUNDARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "decision": {"type": "string", "enum": list(SUPPORTED_DECISIONS)},
        "is_genuine_section_boundary": {"type": "boolean"},
        "classified_role": {
            "type": "string",
            "enum": [
                "SECTION_HEADING", "SUBSECTION_HEADING", "CHAPTER_TITLE",
                "FIGURE_CAPTION", "TABLE_CAPTION", "EQUATION_NUMBER",
                "REPEATED_HEADER", "FOOTNOTE", "BOLD_PARAGRAPH", "AMBIGUOUS",
            ],
        },
        "source_evidence_sufficient": {"type": "boolean"},
        "reason_summary": {"type": "string", "maxLength": 360},
        "remaining_uncertainty": {"type": "boolean"},
    },
    "required": [
        "decision",
        "is_genuine_section_boundary",
        "classified_role",
        "source_evidence_sufficient",
        "reason_summary",
        "remaining_uncertainty",
    ],
}

_DECISION_VALIDATOR = jsonschema.Draft7Validator(DECISION_SCHEMA)
_SECTION_VALIDATOR = jsonschema.Draft7Validator(SECTION_BOUNDARY_SCHEMA)


# ---------------------------------------------------------------------------
# 1. Level Classifier (3-Level Adaptive Thinking Policy)
# ---------------------------------------------------------------------------
def classify_processing_level(
    reasons: list[str] | set[str],
    *,
    has_conflicting_candidates: bool = False,
    has_ambiguous_section: bool = False,
    has_unknown_anomaly: bool = False,
) -> dict[str, Any]:
    """Assign a page/task to LEVEL_1 (validation), LEVEL_2 (local recovery),
    or LEVEL_3 (Adaptive Thinking & Source-Aware Adjudication, bounded reasoning ON)."""
    rset = {str(r).strip() for r in (reasons or []) if str(r).strip()}
    if not rset and not has_conflicting_candidates and not has_ambiguous_section and not has_unknown_anomaly:
        return {
            "level": "LEVEL_1",
            "thinking_enabled": False,
            "task_type": "deterministic_fast_path",
            "budget": {"max_tokens": 0, "reasoning_hint": 0},
            "trigger_reasons": [],
        }

    l3_hits = sorted(rset & LEVEL3_COMPLEX_REASONS)
    if has_conflicting_candidates:
        l3_hits.append("CANDIDATE_CONFLICT")
    if has_ambiguous_section:
        l3_hits.append("AMBIGUOUS_SECTION_BOUNDARY")
    if has_unknown_anomaly:
        l3_hits.append("UNKNOWN_CORRUPTION_ANOMALY")

    if l3_hits:
        task_type = _infer_level3_task_type(set(l3_hits))
        return {
            "level": "LEVEL_3",
            "thinking_enabled": True,
            "task_type": task_type,
            "budget": dict(TASK_REASONING_BUDGETS.get(task_type, TASK_REASONING_BUDGETS["candidate_adjudication"])),
            "trigger_reasons": sorted(set(l3_hits)),
        }

    l2_hits = sorted(rset & LEVEL2_CONTEXTUAL_REASONS)
    if l2_hits:
        return {
            "level": "LEVEL_2",
            "thinking_enabled": False,
            "task_type": "deterministic_contextual_recovery",
            "budget": {"max_tokens": 0, "reasoning_hint": 0},
            "trigger_reasons": l2_hits,
        }

    # Unknown reason not matching Level 1/2/3 hardcoded lists -> escalate to Level 3 unknown_corruption!
    unmapped = sorted(rset - {"ARTIFACT_REMOVED", "LAYOUT_ARTIFACT_VERIFICATION", "CROSS_PAGE_CONTINUATION"})
    if unmapped:
        return {
            "level": "LEVEL_3",
            "thinking_enabled": True,
            "task_type": "unknown_corruption",
            "budget": dict(TASK_REASONING_BUDGETS["unknown_corruption"]),
            "trigger_reasons": unmapped,
        }

    return {
        "level": "LEVEL_1",
        "thinking_enabled": False,
        "task_type": "deterministic_fast_path",
        "budget": {"max_tokens": 0, "reasoning_hint": 0},
        "trigger_reasons": [],
    }


def _infer_level3_task_type(hits: set[str]) -> str:
    if any("MOLECULAR" in h or "CHEMICAL" in h or "SMILES" in h for h in hits):
        return "chemical_structure"
    if any("TABLE" in h or "PARALLEL_QA" in h for h in hits):
        return "table_reconstruction"
    if any("FRAC" in h or "FORMULA" in h or "MATH" in h or "LATEX" in h or "SYMBOL_FONT_PUA" in h or "EQUATION" in h for h in hits):
        return "formula_recovery"
    if any("SCIENTIFIC" in h or "UNIT" in h or "TEMPERATURE" in h or "EXERCISE" in h or "COMPLETENESS" in h for h in hits):
        return "scientific_integrity"
    if any("READING_ORDER" in h or "HORIZONTAL_COLUMN" in h or "MIXED_LAYOUT" in h for h in hits):
        return "mixed_layout"
    if "AMBIGUOUS_SECTION_BOUNDARY" in hits:
        return "section_boundary"
    if "CONTINUITY_MISMATCH" in hits:
        return "cross_page_continuity"
    if "UNKNOWN_CORRUPTION_ANOMALY" in hits:
        return "unknown_corruption"
    return "candidate_adjudication"


# ---------------------------------------------------------------------------
# 2. Ambiguous Section Boundary Heuristic (Triggers Selective Level-3 Reasoning)
# ---------------------------------------------------------------------------
_CLEAR_NUMBERED_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+){0,3}\.?\s+[A-ZА-ЯЎҚҒҲ]|(?:BOB|Боб|§|Глава|Chapter|Section)\s+\d+)",
    re.IGNORECASE,
)
_CLEAR_CAPTION_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\s*[-–.]?\s*(?:rasm|jadval|sxema|chizma|расм|жадвал)|(?:rasm|jadval|table|fig\.?)\s*\d+)",
    re.IGNORECASE,
)


def is_section_boundary_ambiguous(
    candidate_block: dict[str, Any],
    *,
    has_pdf_outline_match: bool = False,
) -> bool:
    """Return True ONLY when a heading candidate is genuinely ambiguous and warrants
    selective Level-3 model adjudication (never calls model on clear numbered headings or captions)."""
    btype = (candidate_block.get("type") or "").lower()
    txt = (candidate_block.get("text") or "").strip()
    if not txt or len(txt) < 4:
        return False
    if has_pdf_outline_match:
        return False
    if _CLEAR_NUMBERED_HEADING_RE.match(txt) or _CLEAR_CAPTION_RE.match(txt):
        return False
    # Ambiguous cases:
    # 1. Heading ending with ':' (e.g. "Dars jarayoni va uning bosqichlari:" or "Izoh:")
    if btype == "heading" and txt.endswith(":"):
        return True
    # 2. Long heading candidate (> 75 chars) or heading ending with period
    if btype == "heading" and (len(txt) > 75 or txt.endswith(".")):
        return True
    # 3. Short standalone ALL-CAPS or bold-looking paragraph between blocks (12..110 chars, no period)
    if btype == "paragraph" and 12 <= len(txt) <= 110 and not txt.endswith((".", "?", "!")) and txt.isupper():
        return True
    return False


# ---------------------------------------------------------------------------
# 3. Persistent Telemetry Table + JSONL Logging (Requirement 11)
# ---------------------------------------------------------------------------
THINKING_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS adaptive_thinking_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc TEXT NOT NULL,
    job_id TEXT,
    document_sha256 TEXT,
    page INTEGER,
    level TEXT NOT NULL,
    task_type TEXT NOT NULL,
    thinking_enabled INTEGER NOT NULL DEFAULT 0,
    thinking_mode_used TEXT NOT NULL,
    model_id TEXT,
    decision TEXT NOT NULL,
    error_types_json TEXT NOT NULL DEFAULT '[]',
    accepted INTEGER NOT NULL DEFAULT 0,
    rejected INTEGER NOT NULL DEFAULT 0,
    unresolved INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER,
    latency_sec REAL NOT NULL DEFAULT 0.0,
    reason_summary TEXT
);
CREATE INDEX IF NOT EXISTS idx_ate_task ON adaptive_thinking_events(task_type);
CREATE INDEX IF NOT EXISTS idx_ate_decision ON adaptive_thinking_events(decision);
"""


def ensure_thinking_telemetry_table(conn: sqlite3.Connection) -> None:
    conn.executescript(THINKING_TABLE_SQL)
    conn.commit()


def record_thinking_event(
    event: dict[str, Any],
    *,
    db_path: Path = QUALITY_DB,
    log_path: Path = THINKING_TELEMETRY_LOG,
) -> None:
    """Persist a single measured Adaptive Thinking event to JSONL + SQLite (non-blocking best effort)."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rec = {
        "timestamp_utc": now,
        "job_id": event.get("job_id") or "",
        "document_sha256": event.get("document_sha256") or "",
        "page": int(event.get("page") or 0),
        "level": str(event.get("level") or "LEVEL_3"),
        "task_type": str(event.get("task_type") or "candidate_adjudication"),
        "thinking_enabled": 1 if event.get("thinking_enabled") else 0,
        "thinking_mode_used": str(event.get("thinking_mode_used") or "unknown"),
        "model_id": event.get("model_id"),
        "decision": str(event.get("decision") or "DEFER"),
        "error_types": list(event.get("error_types") or []),
        "accepted": 1 if event.get("accepted") else 0,
        "rejected": 1 if event.get("rejected") else 0,
        "unresolved": 1 if event.get("unresolved") else 0,
        "input_tokens": int(event.get("input_tokens") or 0),
        "output_tokens": int(event.get("output_tokens") or 0),
        "reasoning_tokens": (int(event["reasoning_tokens"]) if event.get("reasoning_tokens") is not None else None),
        "latency_sec": round(float(event.get("latency_sec") or 0.0), 4),
        "reason_summary": str(event.get("reason_summary") or "")[:360],
    }

    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with _LOG_LOCK:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass

    try:
        if db_path.parent.exists():
            with sqlite3.connect(str(db_path), timeout=15) as conn:
                conn.execute("PRAGMA busy_timeout=15000")
                ensure_thinking_telemetry_table(conn)
                conn.execute(
                    """INSERT INTO adaptive_thinking_events (
                        timestamp_utc, job_id, document_sha256, page, level, task_type,
                        thinking_enabled, thinking_mode_used, model_id, decision,
                        error_types_json, accepted, rejected, unresolved,
                        input_tokens, output_tokens, reasoning_tokens, latency_sec, reason_summary
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        rec["timestamp_utc"], rec["job_id"], rec["document_sha256"], rec["page"],
                        rec["level"], rec["task_type"], rec["thinking_enabled"], rec["thinking_mode_used"],
                        rec["model_id"], rec["decision"], json.dumps(rec["error_types"], ensure_ascii=False),
                        rec["accepted"], rec["rejected"], rec["unresolved"],
                        rec["input_tokens"], rec["output_tokens"], rec["reasoning_tokens"],
                        rec["latency_sec"], rec["reason_summary"],
                    ),
                )
                conn.commit()
    except sqlite3.Error:
        pass


# ---------------------------------------------------------------------------
# 4. Endpoint Thinking Capability Verification (Requirement 3 — Never Fabricates!)
# ---------------------------------------------------------------------------
def _extract_reasoning_from_response(data: dict[str, Any]) -> tuple[str, int | None]:
    """Extract explicit reasoning text and reported reasoning tokens if present."""
    c0 = (data.get("choices") or [{}])[0]
    msg = c0.get("message") or {}
    r_text = msg.get("reasoning_content") or msg.get("reasoning") or ""
    content = msg.get("content") or ""
    if not r_text and "<think>" in content and "</think>" in content:
        m = re.search(r"<think>([\s\S]*?)</think>", content)
        if m:
            r_text = m.group(1).strip()

    u = data.get("usage") or {}
    details = u.get("completion_tokens_details") or u.get("output_tokens_details") or {}
    r_tok = details.get("reasoning_tokens")
    if r_tok is None and "reasoning_tokens" in u:
        r_tok = u.get("reasoning_tokens")
    return r_text, (int(r_tok) if r_tok is not None else None)


def _strip_think_tags(content: str) -> str:
    if not content:
        return ""
    return re.sub(r"<think>[\s\S]*?</think>", "", content).strip()


def probe_thinking_capabilities(*, force: bool = False) -> dict[str, Any]:
    """Verify actual ZehnMind-26B V4.1 thinking/reasoning capabilities via guarded probes.
    Caches result in memory so production does not repeat probes. Never falls back to Qwen."""
    global _CACHED_CAPABILITIES
    with _CAP_LOCK:
        if _CACHED_CAPABILITIES is not None and not force:
            return dict(_CACHED_CAPABILITIES)

    model_id = validate_model(ALLOWED_MODEL, allowed_model_id=ALLOWED_MODEL)
    api = load_api_config()
    caps: dict[str, Any] = {
        "model_id": model_id,
        "verified_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "endpoint_reachable": False,
        "explicit_thinking_supported": False,
        "reasoning_tokens_reported": False,
        "structured_json_with_thinking": False,
        "multimodal_thinking_supported": False,
        "fallback_mode": "structured_adjudication_prompt",
        "probe_error": None,
    }

    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Compare OCR '220o S' vs PDF '220° S'. Return compact JSON with "
                    "decision, error_types, selected_candidate, required_evidence, "
                    "source_evidence_sufficient, reason_summary, remaining_uncertainty."
                ),
            }
        ],
        "temperature": 0.0,
        "max_tokens": 384,
        "chat_template_kwargs": {"enable_thinking": True},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "adaptive_thinking_probe",
                "strict": True,
                "schema": DECISION_SCHEMA,
            },
        },
    }
    validate_outgoing_payload(payload, allowed_model_id=ALLOWED_MODEL)

    t0 = time.perf_counter()
    try:
        resp = get_session().post(api["chat_url"], json=payload, timeout=(15, 60), allow_redirects=False)
        lat = time.perf_counter() - t0
        if resp.status_code == 200:
            data = resp.json()
            served = data.get("model") or model_id
            u = data.get("usage") or {}
            _append_inference_audit(
                model_id, served, 200, "thinking_capability_probe", lat,
                int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0),
                finish_reason=(data.get("choices") or [{}])[0].get("finish_reason"),
            )
            r_txt, r_tok = _extract_reasoning_from_response(data)
            content = _strip_think_tags(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            caps["endpoint_reachable"] = True
            caps["explicit_thinking_supported"] = bool(r_txt) or (r_tok is not None and r_tok > 0)
            caps["reasoning_tokens_reported"] = r_tok is not None
            try:
                parsed = json.loads(content)
                _DECISION_VALIDATOR.validate(parsed)
                caps["structured_json_with_thinking"] = True
            except Exception:
                caps["structured_json_with_thinking"] = False
            caps["multimodal_thinking_supported"] = caps["explicit_thinking_supported"]
            caps["fallback_mode"] = "explicit_enable_thinking" if caps["explicit_thinking_supported"] else "structured_adjudication_prompt"
        else:
            caps["probe_error"] = f"HTTP_{resp.status_code}:{resp.text[:160]}"
            _append_inference_audit(model_id, None, resp.status_code, "probe_http_error", lat, 0, 0, error=caps["probe_error"])
    except Exception as exc:
        caps["probe_error"] = f"{type(exc).__name__}:{str(exc)[:180]}"

    with _CAP_LOCK:
        _CACHED_CAPABILITIES = dict(caps)
    return caps


# ---------------------------------------------------------------------------
# 5. Core Guarded Streaming Adjudication Call (ZehnMind V4.1 ONLY)
# ---------------------------------------------------------------------------
def _call_zehnmind_adjudication(
    *,
    sys_prompt: str,
    user_payload: dict[str, Any],
    schema: dict[str, Any],
    validator: jsonschema.Draft7Validator,
    task_type: str,
    image_b64: str | None = None,
    enable_thinking: bool = True,
) -> dict[str, Any]:
    """Send ONE bounded, strictly-guarded request to `zehnmind-26b-v41` with streaming loop abort.
    Never retries blindly, never falls back to Qwen/V4, and accurately separates reasoning vs output tokens."""
    model_id = validate_model(ALLOWED_MODEL, allowed_model_id=ALLOWED_MODEL)
    api = load_api_config()
    budget = TASK_REASONING_BUDGETS.get(task_type, TASK_REASONING_BUDGETS["candidate_adjudication"])
    max_tokens = int(budget["max_tokens"])

    # Guard against exceeding effective context window
    user_json = json.dumps(user_payload, ensure_ascii=False)
    est_in_tokens = (len(sys_prompt) + len(user_json)) // 3 + (1600 if image_b64 else 0)
    if est_in_tokens + max_tokens >= int(REPORTED_CONTEXT_WINDOW * 0.90):
        user_json = user_json[:40_000]

    msg_content: Any = user_json if not image_b64 else [
        {"type": "text", "text": user_json},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
    ]

    # Respect verified endpoint thinking capability (degrade cleanly if explicit flag unsupported)
    use_explicit_thinking = bool(enable_thinking)
    if _CACHED_CAPABILITIES is not None and not _CACHED_CAPABILITIES.get("explicit_thinking_supported", True):
        use_explicit_thinking = False

    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": msg_content},
        ],
        "temperature": 0.0,
        "repetition_penalty": 1.05,
        "presence_penalty": 0.15,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": use_explicit_thinking},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": f"adaptive_adj_{task_type}",
                "strict": True,
                "schema": schema,
            },
        },
    }
    validate_outgoing_payload(payload, allowed_model_id=ALLOWED_MODEL)

    t0 = time.perf_counter()
    in_t = out_t = 0
    reasoning_t: int | None = None
    served_model = model_id
    finish_reason = None
    aborted_reason = None
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    tail_buf = ""

    try:
        resp = get_session().post(
            api["chat_url"], json=payload, timeout=(15, 120), allow_redirects=False, stream=True,
        )
        if resp.status_code != 200:
            code = resp.status_code
            try:
                body = resp.text[:160]
            finally:
                resp.close()
            lat = time.perf_counter() - t0
            _append_inference_audit(model_id, None, code, "adjudication_http_error", lat, 0, 0, error=f"HTTP_{code}:{body}")
            return {
                "ok": False,
                "error": f"HTTP_{code}",
                "model_id": model_id,
                "thinking_mode_used": "explicit_enable_thinking" if use_explicit_thinking else "structured_adjudication_prompt",
                "usage": {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": None},
                "latency_sec": round(lat, 4),
            }

        ctype = (resp.headers.get("Content-Type") or "").lower()
        try:
            if "text/event-stream" in ctype:
                checked = 0
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    ds = raw_line[5:].strip()
                    if ds == "[DONE]":
                        break
                    try:
                        evt = json.loads(ds)
                    except ValueError:
                        continue
                    if evt.get("model"):
                        served_model = evt["model"]
                    if evt.get("usage"):
                        u = evt["usage"]
                        in_t = int(u.get("prompt_tokens") or in_t)
                        out_t = int(u.get("completion_tokens") or out_t)
                        det = u.get("completion_tokens_details") or u.get("output_tokens_details") or {}
                        if det.get("reasoning_tokens") is not None:
                            reasoning_t = int(det["reasoning_tokens"])
                        elif u.get("reasoning_tokens") is not None:
                            reasoning_t = int(u["reasoning_tokens"])
                    chs = evt.get("choices") or []
                    if chs:
                        if chs[0].get("finish_reason"):
                            finish_reason = chs[0]["finish_reason"]
                        delta = chs[0].get("delta") or {}
                        r_piece = delta.get("reasoning_content") or delta.get("reasoning")
                        if r_piece:
                            reasoning_chunks.append(r_piece)
                            tail_buf = (tail_buf + r_piece)[-512:]
                            checked += len(r_piece)
                        c_piece = delta.get("content")
                        if c_piece:
                            content_chunks.append(c_piece)
                            tail_buf = (tail_buf + c_piece)[-512:]
                            checked += len(c_piece)
                        if checked >= 120:
                            checked = 0
                            lr = has_true_degeneration_loop(tail_buf)
                            if lr:
                                aborted_reason = lr
                                break
                raw_content = "".join(content_chunks)
                raw_reasoning = "".join(reasoning_chunks)
            else:
                data = resp.json()
                served_model = data.get("model") or model_id
                u = data.get("usage") or {}
                in_t = int(u.get("prompt_tokens") or 0)
                out_t = int(u.get("completion_tokens") or 0)
                raw_reasoning, reasoning_t = _extract_reasoning_from_response(data)
                c0 = (data.get("choices") or [{}])[0]
                finish_reason = c0.get("finish_reason")
                raw_content = (c0.get("message") or {}).get("content") or ""
                aborted_reason = has_true_degeneration_loop(raw_reasoning + raw_content)
        finally:
            resp.close()

        lat = time.perf_counter() - t0
        mode_used = (
            "explicit_enable_thinking"
            if (use_explicit_thinking and (raw_reasoning or (reasoning_t is not None and reasoning_t > 0)))
            else "structured_adjudication_prompt"
        )
        if aborted_reason:
            _append_inference_audit(model_id, served_model, 200, "adjudication_stream_aborted", lat, in_t, out_t, finish_reason="stream_aborted", error=aborted_reason)
            return {
                "ok": False,
                "error": f"STREAM_ABORT:{aborted_reason}",
                "model_id": served_model,
                "thinking_mode_used": mode_used,
                "usage": {"input_tokens": in_t, "output_tokens": out_t, "reasoning_tokens": reasoning_t},
                "latency_sec": round(lat, 4),
            }

        _append_inference_audit(model_id, served_model, 200, "adjudication_success", lat, in_t, out_t, finish_reason=finish_reason)
        cleaned_json = _strip_think_tags(raw_content)
        parsed = json.loads(cleaned_json)
        validator.validate(parsed)

        return {
            "ok": True,
            "result": parsed,
            "model_id": served_model,
            "thinking_mode_used": mode_used,
            "reasoning_chars": len(raw_reasoning),
            "usage": {"input_tokens": in_t, "output_tokens": out_t, "reasoning_tokens": reasoning_t},
            "latency_sec": round(lat, 4),
            "finish_reason": finish_reason,
        }
    except Exception as exc:
        lat = time.perf_counter() - t0
        return {
            "ok": False,
            "error": f"{type(exc).__name__}:{str(exc)[:180]}",
            "model_id": model_id,
            "thinking_mode_used": "explicit_enable_thinking" if use_explicit_thinking else "structured_adjudication_prompt",
            "usage": {"input_tokens": in_t, "output_tokens": out_t, "reasoning_tokens": reasoning_t},
            "latency_sec": round(lat, 4),
        }


# ---------------------------------------------------------------------------
# 6. High-Level Source-Aware Page Adjudication & Ambiguous Section Detection
# ---------------------------------------------------------------------------
ADJUDICATION_SYSTEM_PROMPT = (
    "You are a Senior Uzbek OCR & Document Quality Adjudicator operating on ZehnMind-26B V4.1.\n"
    "Analyze ALL supplied source evidence carefully before selecting a compact machine-readable decision.\n"
    "STRICT RULES:\n"
    "1. NEVER accept corrupted content merely because it looks linguistically or mathematically plausible.\n"
    "2. Compare raw OCR, current candidate, deterministic candidate, native PDF text, layout metadata, and any provided PDF image.\n"
    "3. Identify BOTH known error types (FORMULA_CORRUPTION, MISSING_SYMBOL, TABLE_STRUCTURE_CORRUPTION, "
    "FRAGMENTED_MOLECULAR_STRUCTURE, READING_ORDER_CORRUPTION, MISSING_CONTENT, NUMERICAL_CONFLICT, "
    "AMBIGUOUS_SECTION_BOUNDARY) AND previously unseen anomalies (name them concisely in UPPER_SNAKE_CASE).\n"
    "4. If source evidence is missing or ambiguous for visual formulas/diagrams/tables, set `source_evidence_sufficient=false`, "
    "`required_evidence='ORIGINAL_PDF_REGION'` (or `'EXTERNAL_OCSR'`), and choose `VISION_RECOVERY`, `DEFER`, or `QUARANTINE`.\n"
    "5. NEVER invent missing formulas, table cells, chemical bonds, or source text. Keep `reason_summary` concise (<= 2 sentences)."
)

SECTION_ADJUDICATION_SYSTEM_PROMPT = (
    "You are a Senior Uzbek Document Structure & Section-Boundary Adjudicator.\n"
    "Determine whether the ambiguous heading candidate is a GENUINE logical section boundary "
    "(so ONE COMPLETE LOGICAL SECTION = ONE JSONL ROW is preserved) OR a non-boundary element "
    "(FIGURE_CAPTION, TABLE_CAPTION, EQUATION_NUMBER, REPEATED_HEADER, FOOTNOTE, BOLD_PARAGRAPH).\n"
    "Use previous section title, candidate text, following paragraphs, typography, and PDF outline.\n"
    "If uncertain without full source evidence, set `remaining_uncertainty=true` and choose `DEFER`."
)


def adjudicate_complex_page(
    *,
    job_id: str,
    document_sha256: str,
    page_id: int,
    raw_ocr_text: str,
    primary_candidate: dict[str, Any],
    deterministic_candidate: dict[str, Any] | None,
    detected_flags: list[dict[str, Any]],
    native_pdf_text: str = "",
    layout_metadata: dict[str, Any] | None = None,
    neighbor_context: str = "",
    previous_recovery: dict[str, Any] | None = None,
    image_b64: str | None = None,
    log_telemetry: bool = True,
) -> dict[str, Any]:
    """Run Level-3 Adaptive Thinking & Source-Aware Adjudication on a complex page.
    Returns compact structured decision + independent verification status + token telemetry."""
    reasons = [f.get("reason", "") for f in (detected_flags or []) if f.get("reason")]
    level_info = classify_processing_level(
        reasons,
        has_conflicting_candidates=bool(previous_recovery),
    )
    task_type = level_info["task_type"]

    def _compact_page(pg: dict[str, Any] | None, limit: int = 2400) -> str:
        if not pg:
            return ""
        parts = [f"[{b.get('type','p')}] {b.get('text','')}" for b in (pg.get("blocks") or [])]
        return "\n".join(parts)[:limit]

    evidence_payload: dict[str, Any] = {
        "page": page_id,
        "task_type": task_type,
        "detected_flags": detected_flags[:12],
        "raw_ocr_excerpt": (raw_ocr_text or "")[:1800],
        "primary_candidate": _compact_page(primary_candidate, 2000),
        "deterministic_candidate": _compact_page(deterministic_candidate, 2000),
        "native_pdf_excerpt": (native_pdf_text or "")[:1800],
        "layout_metadata": layout_metadata or {},
        "neighbor_context": (neighbor_context or "")[:600],
        "has_previous_recovery": bool(previous_recovery),
        "previous_recovery": _compact_page(previous_recovery, 1400),
        "has_original_pdf_image": bool(image_b64),
    }

    call = _call_zehnmind_adjudication(
        sys_prompt=ADJUDICATION_SYSTEM_PROMPT,
        user_payload=evidence_payload,
        schema=DECISION_SCHEMA,
        validator=_DECISION_VALIDATOR,
        task_type=task_type,
        image_b64=image_b64,
        enable_thinking=level_info["thinking_enabled"],
    )

    if not call["ok"]:
        fallback_decision = {
            "decision": "DEFER",
            "error_types": sorted(set(reasons))[:10] or ["ADJUDICATION_UNAVAILABLE"],
            "selected_candidate": None,
            "required_evidence": "ORIGINAL_PDF_REGION",
            "source_evidence_sufficient": False,
            "reason_summary": f"Adjudication deferred cleanly ({call['error']}).",
            "remaining_uncertainty": True,
        }
        if log_telemetry:
            record_thinking_event({
                "job_id": job_id,
                "document_sha256": document_sha256,
                "page": page_id,
                "level": level_info["level"],
                "task_type": task_type,
                "thinking_enabled": level_info["thinking_enabled"],
                "thinking_mode_used": call["thinking_mode_used"],
                "model_id": call["model_id"],
                "decision": "DEFER",
                "error_types": fallback_decision["error_types"],
                "accepted": False,
                "rejected": False,
                "unresolved": True,
                "input_tokens": call["usage"]["input_tokens"],
                "output_tokens": call["usage"]["output_tokens"],
                "reasoning_tokens": call["usage"]["reasoning_tokens"],
                "latency_sec": call["latency_sec"],
                "reason_summary": fallback_decision["reason_summary"],
            })
        return {
            "ok": False,
            "level_info": level_info,
            "decision": fallback_decision,
            "independent_verification": {"checked": False, "approved": False, "override_reason": call["error"]},
            "model_id": call["model_id"],
            "thinking_mode_used": call["thinking_mode_used"],
            "usage": call["usage"],
            "latency_sec": call["latency_sec"],
        }

    decision_obj = call["result"]
    # Step 8: Independent Post-Adjudication Verification — model NEVER bypasses hard quality gates!
    chosen_map = {
        "primary": primary_candidate,
        "deterministic": deterministic_candidate or primary_candidate,
        "previous_recovery": previous_recovery,
    }
    chosen_pg = chosen_map.get(decision_obj.get("selected_candidate") or "")
    indep = verify_adjudicated_decision(
        decision_obj,
        selected_page_obj=chosen_pg,
        raw_ocr_text=raw_ocr_text,
        native_pdf_text=native_pdf_text,
    )

    accepted = bool(indep["approved"] and decision_obj["decision"] == "ACCEPT_CANDIDATE")
    rejected = bool(decision_obj["decision"] == "ACCEPT_CANDIDATE" and not indep["approved"])
    unresolved = bool(decision_obj["decision"] in {"DEFER", "QUARANTINE"} or rejected or decision_obj.get("remaining_uncertainty"))

    if log_telemetry:
        record_thinking_event({
            "job_id": job_id,
            "document_sha256": document_sha256,
            "page": page_id,
            "level": level_info["level"],
            "task_type": task_type,
            "thinking_enabled": level_info["thinking_enabled"],
            "thinking_mode_used": call["thinking_mode_used"],
            "model_id": call["model_id"],
            "decision": indep["final_decision"],
            "error_types": decision_obj.get("error_types") or [],
            "accepted": accepted,
            "rejected": rejected,
            "unresolved": unresolved,
            "input_tokens": call["usage"]["input_tokens"],
            "output_tokens": call["usage"]["output_tokens"],
            "reasoning_tokens": call["usage"]["reasoning_tokens"],
            "latency_sec": call["latency_sec"],
            "reason_summary": decision_obj.get("reason_summary") or "",
        })

    return {
        "ok": True,
        "level_info": level_info,
        "decision": decision_obj,
        "independent_verification": indep,
        "model_id": call["model_id"],
        "thinking_mode_used": call["thinking_mode_used"],
        "usage": call["usage"],
        "latency_sec": call["latency_sec"],
    }


def adjudicate_ambiguous_section_boundary(
    *,
    job_id: str,
    document_sha256: str,
    page_id: int,
    candidate_block: dict[str, Any],
    previous_section_heading: str = "",
    following_text: str = "",
    pdf_outline_nearby: list[str] | None = None,
    typography_meta: dict[str, Any] | None = None,
    log_telemetry: bool = True,
) -> dict[str, Any]:
    """Selective Level-3 model-assisted adjudication for ambiguous section headings ONLY."""
    payload = {
        "page": page_id,
        "previous_section_heading": (previous_section_heading or "")[:240],
        "candidate_block_type": candidate_block.get("type"),
        "candidate_text": (candidate_block.get("text") or "")[:300],
        "following_paragraphs_excerpt": (following_text or "")[:900],
        "pdf_outline_nearby": (pdf_outline_nearby or [])[:10],
        "typography_meta": typography_meta or {},
    }
    call = _call_zehnmind_adjudication(
        sys_prompt=SECTION_ADJUDICATION_SYSTEM_PROMPT,
        user_payload=payload,
        schema=SECTION_BOUNDARY_SCHEMA,
        validator=_SECTION_VALIDATOR,
        task_type="section_boundary",
        enable_thinking=True,
    )
    if not call["ok"]:
        return {
            "ok": False,
            "decision": {
                "decision": "DEFER",
                "is_genuine_section_boundary": False,
                "classified_role": "AMBIGUOUS",
                "source_evidence_sufficient": False,
                "reason_summary": f"Section adjudication deferred ({call['error']}).",
                "remaining_uncertainty": True,
            },
            "model_id": call["model_id"],
            "usage": call["usage"],
            "latency_sec": call["latency_sec"],
        }

    res = call["result"]
    if log_telemetry:
        record_thinking_event({
            "job_id": job_id,
            "document_sha256": document_sha256,
            "page": page_id,
            "level": "LEVEL_3",
            "task_type": "section_boundary",
            "thinking_enabled": True,
            "thinking_mode_used": call["thinking_mode_used"],
            "model_id": call["model_id"],
            "decision": res["decision"],
            "error_types": [f"SECTION_ROLE:{res['classified_role']}"],
            "accepted": res["decision"] in {"ACCEPT_CANDIDATE", "RECLASSIFY_BLOCK", "RECONCILE_SECTION"} and not res["remaining_uncertainty"],
            "rejected": False,
            "unresolved": res["remaining_uncertainty"] or res["decision"] in {"DEFER", "QUARANTINE"},
            "input_tokens": call["usage"]["input_tokens"],
            "output_tokens": call["usage"]["output_tokens"],
            "reasoning_tokens": call["usage"]["reasoning_tokens"],
            "latency_sec": call["latency_sec"],
            "reason_summary": res["reason_summary"],
        })
    return {
        "ok": True,
        "decision": res,
        "model_id": call["model_id"],
        "thinking_mode_used": call["thinking_mode_used"],
        "usage": call["usage"],
        "latency_sec": call["latency_sec"],
    }


# ---------------------------------------------------------------------------
# 7. Independent Post-Adjudication Verification Gate (Requirement 8)
# ---------------------------------------------------------------------------
def verify_adjudicated_decision(
    decision_obj: dict[str, Any],
    *,
    selected_page_obj: dict[str, Any] | None = None,
    raw_ocr_text: str = "",
    native_pdf_text: str = "",
) -> dict[str, Any]:
    """Independently verify any model decision. Model confidence or `ACCEPT_CANDIDATE`
    can NEVER override hard Unicode, LaTeX, table, scientific, chemical, or engineering corruption."""
    dec = decision_obj.get("decision", "DEFER")
    if dec != "ACCEPT_CANDIDATE":
        return {
            "checked": True,
            "approved": False,
            "final_decision": dec,
            "blocking_errors": [],
            "override_reason": None,
        }

    if not decision_obj.get("source_evidence_sufficient") or decision_obj.get("remaining_uncertainty"):
        return {
            "checked": True,
            "approved": False,
            "final_decision": "VISION_RECOVERY",
            "blocking_errors": ["INSUFFICIENT_SOURCE_EVIDENCE"],
            "override_reason": "Model voted ACCEPT_CANDIDATE without sufficient source evidence.",
        }

    if not selected_page_obj or not selected_page_obj.get("blocks"):
        return {
            "checked": True,
            "approved": False,
            "final_decision": "DEFER",
            "blocking_errors": ["NO_SELECTED_CANDIDATE_CONTENT"],
            "override_reason": "Model voted ACCEPT_CANDIDATE without a concrete candidate.",
        }

    blocking: list[str] = []
    for idx, blk in enumerate(selected_page_obj.get("blocks") or []):
        btype = (blk.get("type") or "paragraph").lower()
        txt = blk.get("text") or ""
        for fe in validate_latex_formulas(txt, block_type=btype):
            blocking.append(f"LATEX:{fe}")
        if btype == "table":
            for te in validate_table(txt):
                blocking.append(f"TABLE:{te}")
        for cf in detect_corruption(txt, block_type=btype):
            if cf in {"REPLACEMENT_CHARACTER", "PRIVATE_USE_CHARACTER", "MOJIBAKE_CORRUPTION", "HORIZONTAL_COLUMN_MERGE_REVIEW"}:
                blocking.append(f"CORRUPT:{cf}")

    sci = evaluate_scientific_integrity(selected_page_obj, raw_ocr_text=raw_ocr_text, native_pdf_text=native_pdf_text)
    if sci["has_critical_error"]:
        for sf in sci["flags"]:
            if sf["reason"] not in {"CHEMICAL_FORMULA_SOURCE_CHECK", "UNIT_CASE_INCONSISTENCY_REVIEW"}:
                blocking.append(f"SCIENTIFIC:{sf['reason']}")

    chem = evaluate_chemical_integrity(selected_page_obj, raw_ocr_text=raw_ocr_text)
    if chem["has_critical_chemical_error"]:
        for cf in chem["flags"]:
            blocking.append(f"CHEMICAL:{cf['reason']}")

    eng = evaluate_engineering_integrity(selected_page_obj)
    if eng["has_critical_engineering_error"]:
        for ef in eng["flags"]:
            blocking.append(f"ENGINEERING:{ef['reason']}")

    blocking = sorted(set(blocking))
    if blocking:
        return {
            "checked": True,
            "approved": False,
            "final_decision": "VISION_RECOVERY",
            "blocking_errors": blocking,
            "override_reason": f"Independent validator rejected ACCEPT_CANDIDATE due to {len(blocking)} critical errors.",
        }

    return {
        "checked": True,
        "approved": True,
        "final_decision": "ACCEPT_CANDIDATE",
        "blocking_errors": [],
        "override_reason": None,
    }


def query_thinking_metrics(db_path: Path = QUALITY_DB) -> dict[str, Any]:
    """Read measured Adaptive Thinking dashboard metrics from SQLite (fast, read-only, zero fabrication)."""
    out: dict[str, Any] = {
        "deterministic_corrections": 0,
        "normal_model_corrections": 0,
        "thinking_enabled_requests": 0,
        "reasoning_assisted_decisions": 0,
        "reasoning_tokens_reported": 0,
        "model_assisted_formula_recovery": 0,
        "model_assisted_table_reconstruction": 0,
        "model_assisted_section_detection": 0,
        "accepted_candidates": 0,
        "rejected_candidates": 0,
        "unresolved_cases": 0,
        "additional_api_input_tokens": 0,
        "additional_api_output_tokens": 0,
        "thinking_avg_latency_sec": None,
        "recovery_success_rate_pct": None,
    }
    if not db_path.is_file():
        return out
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5) as conn:
            conn.execute("PRAGMA query_only=ON")
            # Level 1 deterministic count from page_quality
            r_det = conn.execute(
                "SELECT COUNT(*) FROM page_quality WHERE route IN ('CLEAN_CANDIDATE', 'DETERMINISTIC_FIX')"
            ).fetchone()
            if r_det:
                out["deterministic_corrections"] = int(r_det[0] or 0)

            tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='adaptive_thinking_events'"
            ).fetchone()
            if not tbl:
                return out

            row = conn.execute("""
                SELECT
                    SUM(CASE WHEN level = 'LEVEL_2' THEN 1 ELSE 0 END),
                    SUM(CASE WHEN thinking_enabled = 1 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN level = 'LEVEL_3' THEN 1 ELSE 0 END),
                    COALESCE(SUM(CASE WHEN reasoning_tokens IS NOT NULL THEN reasoning_tokens ELSE 0 END), 0),
                    SUM(CASE WHEN task_type IN ('formula_recovery', 'scientific_integrity', 'chemical_structure') THEN 1 ELSE 0 END),
                    SUM(CASE WHEN task_type IN ('table_reconstruction', 'mixed_layout') THEN 1 ELSE 0 END),
                    SUM(CASE WHEN task_type = 'section_boundary' THEN 1 ELSE 0 END),
                    COALESCE(SUM(accepted), 0),
                    COALESCE(SUM(rejected), 0),
                    COALESCE(SUM(unresolved), 0),
                    COALESCE(SUM(input_tokens), 0),
                    COALESCE(SUM(output_tokens), 0),
                    AVG(CASE WHEN thinking_enabled = 1 AND latency_sec > 0 THEN latency_sec END)
                FROM adaptive_thinking_events
            """).fetchone()
            if row:
                out["normal_model_corrections"] = int(row[0] or 0)
                out["thinking_enabled_requests"] = int(row[1] or 0)
                out["reasoning_assisted_decisions"] = int(row[2] or 0)
                out["reasoning_tokens_reported"] = int(row[3] or 0)
                out["model_assisted_formula_recovery"] = int(row[4] or 0)
                out["model_assisted_table_reconstruction"] = int(row[5] or 0)
                out["model_assisted_section_detection"] = int(row[6] or 0)
                out["accepted_candidates"] = int(row[7] or 0)
                out["rejected_candidates"] = int(row[8] or 0)
                out["unresolved_cases"] = int(row[9] or 0)
                out["additional_api_input_tokens"] = int(row[10] or 0)
                out["additional_api_output_tokens"] = int(row[11] or 0)
                out["thinking_avg_latency_sec"] = round(float(row[12]), 3) if row[12] is not None else None
                total_dec = out["accepted_candidates"] + out["rejected_candidates"] + out["unresolved_cases"]
                if total_dec > 0:
                    out["recovery_success_rate_pct"] = round(100.0 * out["accepted_candidates"] / total_dec, 1)
    except sqlite3.Error:
        pass
    return out
