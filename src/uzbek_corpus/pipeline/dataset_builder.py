import argparse
import hashlib
import json
import re
import sqlite3
import time
import unicodedata

from collections import Counter, defaultdict
from pathlib import Path

from uzbek_corpus.config import DB, FINAL_DATASET_DIR as DEFAULT_OUTPUT, QUALITY_DB, ROOT
from uzbek_corpus.validators.block_classifier import (
    SECTION_BOUNDARY_CLASSES,
    classify_page_blocks,
)
from uzbek_corpus.validators.chemical_validator import evaluate_chemical_integrity
from uzbek_corpus.validators.engineering_validator import evaluate_engineering_integrity
from uzbek_corpus.validators.scientific_validator import evaluate_scientific_integrity
from uzbek_corpus.validators.table_validator import validate_table
from uzbek_corpus.validators.text_normalizer import (
    detect_corruption,
    detect_poetry_or_columns,
    detect_repeated_running_headers,
    is_watermark_text,
    normalize_text,
    strip_watermark_lines,
    validate_latex_formulas,
)

NUM_SHARDS = 4
TERMINAL_PUNCT = set(".!?…»\"”):;")

HARD_CORRUPTION_FLAGS = {
    "REPLACEMENT_CHARACTER",
    "PRIVATE_USE_CHARACTER",
    "INVALID_CONTROL_CHARACTER",
    "MOJIBAKE_CORRUPTION",
    "UNBALANCED_DISPLAY_MATH",
    "UNBALANCED_INLINE_MATH",
    "UNBALANCED_MATH_BRACES",
    "UNBALANCED_LATEX_ENVIRONMENT",
    "UNBALANCED_LEFT_RIGHT",
    "INCOMPLETE_LATEX_FRAC",
    "INCOMPLETE_LATEX_COMMAND",
    "MISSING_SCRIPT_ARGUMENT",
    "REPEATED_FORMULA_FRAGMENT",
    "CORRUPTED_MATH_OPERATOR",
    "CORRUPTED_FORMULA_SYMBOLS",
    "SYMBOL_FONT_PUA_MATH",
    "INVALID_LATEX_ESCAPE",
    "FORMULA_UNICODE_CORRUPTION",
    "EMPTY_FORMULA_BLOCK",
    "EMPTY_MATH_EXPRESSION",
}


def _load_best_candidates(conn, *, job_ids=None):
    """
    Load accepted recovery candidates from candidate_decisions (preferring
    acceptance_v2 over acceptance_v1). Returns {(job_id, page): path_str}.
    """
    best = {}
    if job_ids is not None and not job_ids:
        return best
    requested = tuple(job_ids or ())
    scope = " AND job_id IN (" + ",".join("?" for _ in requested) + ")" if requested else ""
    try:
        rows = conn.execute("""
            SELECT engine_version, job_id, page, decision,
                   selected_candidate, details_json
            FROM candidate_decisions
            WHERE selected_candidate IS NOT NULL
              AND decision IN (
                  'VISION_CANDIDATE',
                  'AGREEMENT_CANDIDATE',
                  'TEXT_CANDIDATE'
              )
        """ + scope, requested).fetchall()
    except sqlite3.OperationalError:
        return best

    priority = {"acceptance_v1": 1, "acceptance_v2": 2, "acceptance_v3": 3}
    chosen_prio = {}

    for ver, job_id, page, decision, sel_kind, details_json in rows:
        key = (job_id, page)
        prio = priority.get(ver, 0)
        if prio < chosen_prio.get(key, -1):
            continue
        details = json.loads(details_json)
        cand_path = None
        if ver in {"acceptance_v2", "acceptance_v3"}:
            sel = details.get("selected") or {}
            cand_path = sel.get("path")
        else:
            if sel_kind == "VISION":
                cand_path = details.get("vision_result_path")
            elif sel_kind == "TEXT":
                cand_path = details.get("text_result_path")

        if cand_path and Path(cand_path).is_file():
            best[key] = {
                "path": cand_path,
                "kind": sel_kind,
                "decision": decision,
                "engine_version": ver,
                "source_verified": bool(details.get("source_verified")),
            }
            chosen_prio[key] = prio

    return best


def _load_quality_candidates():
    """
    Load page-level quality triage & post-processed candidates from
    `quality_pipeline_v1.sqlite` (read-only).
    Returns {(job_id, page): {route, candidate_status, source_verified, candidate_path, remaining_reasons}}.
    """
    if not QUALITY_DB.is_file():
        return {}
    out = {}
    try:
        with sqlite3.connect(f"file:{QUALITY_DB}?mode=ro", uri=True, timeout=30) as qconn:
            for row in qconn.execute("""
                SELECT job_id, page, route, candidate_status, source_verified,
                       candidate_path, remaining_reasons_json
                FROM page_quality
            """):
                out[(row[0], row[1])] = {
                    "route": row[2],
                    "candidate_status": row[3],
                    "source_verified": bool(row[4]),
                    "candidate_path": row[5],
                    "remaining_reasons": json.loads(row[6]) if row[6] else [],
                }
    except sqlite3.Error:
        return {}
    return out


def _load_page_record(job_row, page_id, best_candidates, quality_map=None, mode="final"):
    """
    Load a single page dict {page, blocks, continues_from_previous, continues_to_next}
    respecting source-fidelity priority:
      1. Accepted Vision/Source candidate from `candidate_decisions`
      2. Deterministically post-processed candidate from `quality_candidates_v1`
      3. Immutable main Qwen correction output
    In 'final' mode, skips unresolved/quarantined pages when quality_map is present.
    """
    key = (job_row["job_id"], page_id)
    cand = best_candidates.get(key)
    qinfo = (quality_map or {}).get(key)
    source_kind = job_row["status"]

    if cand:
        data = json.loads(Path(cand["path"]).read_text(encoding="utf-8"))
        # Support both Qwen/Vision result format and quality_candidates_v1 format
        if "pages" in data and isinstance(data["pages"], dict) and str(page_id) in data["pages"]:
            pg = data["pages"][str(page_id)].get("page")
            if pg:
                return pg, {
                    "tier": f"{cand['engine_version']}:{cand['decision']}",
                    "candidate_ref": cand["path"],
                    "source_verified": cand.get("source_verified", False),
                    "unresolved_issues": [],
                }
        corrected = data.get("corrected", {})
        pages = corrected.get("pages", [])
        match = next((p for p in pages if p["page"] == page_id), None)
        if match:
            return match, {
                "tier": f"{cand['engine_version']}:{cand['decision']}",
                "candidate_ref": cand["path"],
                "source_verified": cand.get("source_verified", False),
                "unresolved_issues": [],
            }

    if qinfo is not None:
        if mode == "final" and qinfo["candidate_status"] not in {
            "structurally_valid",
            "source_verified",
            "final_approved",
        }:
            return None, {"tier": f"skipped:{qinfo['candidate_status']}"}
        cpath = qinfo.get("candidate_path")
        if cpath and Path(cpath).is_file():
            cdata = json.loads(Path(cpath).read_text(encoding="utf-8"))
            pg_entry = (cdata.get("pages") or {}).get(str(page_id)) if isinstance(cdata.get("pages"), dict) else None
            if pg_entry and pg_entry.get("page"):
                return pg_entry["page"], {
                    "tier": f"quality_v2:{qinfo['candidate_status']}",
                    "candidate_ref": cpath,
                    "source_verified": qinfo["source_verified"],
                    "unresolved_issues": qinfo["remaining_reasons"],
                }
            # Also support column_recovery result.json format (corrected.pages[])
            corr_pages = (cdata.get("corrected") or {}).get("pages") or []
            col_match = next((p for p in corr_pages if p.get("page") == page_id), None)
            if col_match:
                return col_match, {
                    "tier": f"column_recovery:{qinfo['candidate_status']}",
                    "candidate_ref": cpath,
                    "source_verified": qinfo["source_verified"],
                    "unresolved_issues": qinfo["remaining_reasons"],
                }

    out_path = job_row["output_path"]
    if not out_path or not Path(out_path).is_file():
        return None, {"tier": "missing_output"}

    data = json.loads(Path(out_path).read_text(encoding="utf-8"))
    corrected = data.get("corrected", {})
    match = next((p for p in corrected.get("pages", []) if p["page"] == page_id), None)
    return match, {
        "tier": f"correction:{source_kind}",
        "candidate_ref": out_path,
        "source_verified": False,
        "unresolved_issues": qinfo["remaining_reasons"] if qinfo else [],
    }


def _should_merge_cross_page(prev_page, cur_page, prev_block, cur_block):
    """
    Decide whether the last paragraph of prev_page and first paragraph of cur_page
    belong to the same continuous sentence/paragraph across a consecutive page boundary.
    """
    if cur_page["page"] != prev_page["page"] + 1:
        return False
    if prev_block["type"] != "paragraph" or cur_block["type"] != "paragraph":
        return False

    prev_text = prev_block["text"].rstrip()
    cur_text = cur_block["text"].lstrip()
    if not prev_text or not cur_text:
        return False

    # Respect poetry boundaries
    if (
        detect_poetry_or_columns(prev_text)["is_poetry"]
        or detect_poetry_or_columns(cur_text)["is_poetry"]
    ):
        return False

    explicit = bool(
        prev_page.get("continues_to_next")
        and cur_page.get("continues_from_previous")
    )
    partial_flag = bool(
        prev_page.get("continues_to_next")
        or cur_page.get("continues_from_previous")
    )

    ends_hyphen = bool(re.search(r"[A-Za-z\u0400-\u052F]-$", prev_text))
    ends_terminal = prev_text[-1] in TERMINAL_PUNCT
    starts_lower = cur_text[0].islower()

    if ends_hyphen and starts_lower:
        return True
    if explicit and not ends_terminal:
        return True
    if partial_flag and (not ends_terminal) and starts_lower:
        return True
    if (not ends_terminal) and starts_lower:
        return True
    return False


def _merge_paragraph_texts(prev_text, cur_text):
    prev_text = prev_text.rstrip()
    cur_text = cur_text.lstrip()
    if re.search(r"[A-Za-z\u0400-\u052F]-$", prev_text) and cur_text and cur_text[0].islower():
        return prev_text[:-1] + cur_text
    return prev_text + " " + cur_text


def assemble_document_sections(doc_meta, ordered_pages, strict_soft_flags=False):
    """
    Apply document-level deterministic cleanup, cross-page continuity merging,
    logical section assembly, and per-section quality validation.
    Returns (accepted_sections, quarantined_sections, doc_stats).
    """
    doc_stats = Counter()

    # Step 1: Normalize blocks & strip verified watermarks per page
    cleaned_pages = []
    for pg in ordered_pages:
        new_blocks = []
        for blk in pg.get("blocks", []):
            btype = blk["type"]
            raw_txt = blk["text"]
            if is_watermark_text(raw_txt):
                doc_stats["watermark_blocks_removed"] += 1
                continue
            txt, wm_removed = strip_watermark_lines(raw_txt)
            doc_stats["watermark_lines_removed"] += len(wm_removed)
            txt = normalize_text(txt, block_type=btype).strip()
            if not txt:
                continue
            new_blocks.append({"type": btype, "text": txt})

        enriched, _ = classify_page_blocks({"blocks": new_blocks})
        cleaned_pages.append({
            "page": pg["page"],
            "blocks": enriched,
            "continues_from_previous": bool(pg.get("continues_from_previous", False)),
            "continues_to_next": bool(pg.get("continues_to_next", False)),
            "source_tier": pg.get("source_tier", "unknown"),
            "candidate_ref": pg.get("candidate_ref"),
            "source_verified": bool(pg.get("source_verified", False)),
            "unresolved_issues": list(pg.get("unresolved_issues") or []),
        })

    # Step 2: Detect & remove genuine repeated running headers across the document
    running_headers = detect_repeated_running_headers(
        [p["blocks"] for p in cleaned_pages]
    )
    if running_headers:
        for pg in cleaned_pages:
            blocks = pg["blocks"]
            if blocks and blocks[0]["text"].strip() in running_headers:
                blocks.pop(0)
                doc_stats["running_headers_removed"] += 1
            if blocks and blocks[-1]["text"].strip() in running_headers:
                blocks.pop()
                doc_stats["running_headers_removed"] += 1

    # Step 3: Logical section assembly with cross-page continuity & discontinuity tracking
    raw_sections = []
    current = None
    prev_page = None

    def _flush():
        nonlocal current
        if current and current["blocks"]:
            raw_sections.append(current)
        current = None

    def _new_section(page_num, source_tier, discontinuity=False):
        return {
            "blocks": [],
            "headings": [],
            "pages": [],
            "source_tiers": set(),
            "candidate_refs": set(),
            "all_source_verified": True,
            "unresolved_issues": set(),
            "discontinuities": [page_num] if discontinuity else [],
        }

    for pg in cleaned_pages:
        page_num = pg["page"]
        blocks = pg["blocks"]

        if not blocks:
            doc_stats["empty_cleaned_pages"] += 1
            # Do not bridge across an empty/missing page
            _flush()
            prev_page = None
            continue

        discontinuous = (
            prev_page is not None and page_num != prev_page["page"] + 1
        )
        if discontinuous:
            doc_stats["page_discontinuities"] += 1
            _flush()

        for idx, blk in enumerate(blocks):
            btype = blk["type"]

            # Start a new logical section ONLY on true structural section boundaries
            is_boundary = bool(blk.get("is_section_boundary")) or (blk.get("structural_role") in SECTION_BOUNDARY_CLASSES)
            if btype == "heading" and is_boundary:
                if current and any(b["type"] != "heading" for b in current["blocks"]):
                    _flush()
                if current is None:
                    current = _new_section(page_num, pg["source_tier"], discontinuity=discontinuous)
                    discontinuous = False
                current["headings"].append(blk["text"])
                current["blocks"].append(dict(blk))
            else:
                if current is None:
                    current = _new_section(page_num, pg["source_tier"], discontinuity=discontinuous)
                    discontinuous = False

                # Attempt cross-page sentence/paragraph merge on first block of consecutive page
                if (
                    idx == 0
                    and prev_page is not None
                    and not discontinuous
                    and current["blocks"]
                    and _should_merge_cross_page(
                        prev_page, pg, current["blocks"][-1], blk
                    )
                ):
                    current["blocks"][-1]["text"] = _merge_paragraph_texts(
                        current["blocks"][-1]["text"], blk["text"]
                    )
                    doc_stats["cross_page_merges"] += 1
                else:
                    current["blocks"].append(dict(blk))

            if not current["pages"] or current["pages"][-1] != page_num:
                current["pages"].append(page_num)
            current["source_tiers"].add(pg["source_tier"])
            if pg.get("candidate_ref"):
                current["candidate_refs"].add(pg["candidate_ref"])
            if not pg.get("source_verified"):
                current["all_source_verified"] = False
            for ui in pg.get("unresolved_issues") or []:
                current["unresolved_issues"].add(ui)

        prev_page = pg

    _flush()

    # Step 4: Validate each assembled section
    accepted = []
    quarantined = []

    for sec_idx, sec in enumerate(raw_sections, start=1):
        hard_errors = []
        soft_flags = []

        for blk in sec["blocks"]:
            btype = blk["type"]
            txt = blk["text"]

            if btype == "table":
                t_errs = validate_table(txt)
                for e in t_errs:
                    hard_errors.append(f"TABLE:{e}")

            f_errs = validate_latex_formulas(txt, block_type=btype)
            hard_errors.extend(f_errs)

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

        chem_sec = evaluate_chemical_integrity({"page": sec["pages"][0] if sec["pages"] else 0, "blocks": sec["blocks"]})
        if chem_sec["has_critical_chemical_error"]:
            for cf in chem_sec["flags"]:
                hard_errors.append(f"CHEMICAL:{cf['reason']}")

        eng_sec = evaluate_engineering_integrity({"page": sec["pages"][0] if sec["pages"] else 0, "blocks": sec["blocks"]})
        if eng_sec["has_critical_engineering_error"]:
            for ef in eng_sec["flags"]:
                if ef["reason"] != "NUMERICAL_CONSISTENCY_CONFLICT" or not sec.get("source_confirmed_numerical_inconsistency"):
                    hard_errors.append(f"ENGINEERING:{ef['reason']}")

            c_flags = detect_corruption(txt, block_type=btype)
            for cf in c_flags:
                if cf in HARD_CORRUPTION_FLAGS:
                    hard_errors.append(cf)
                else:
                    soft_flags.append(cf)

        full_text = unicodedata.normalize(
            "NFC",
            "\n\n".join(b["text"] for b in sec["blocks"])
        ).strip()

        if not full_text:
            hard_errors.append("EMPTY_SECTION")
        if not unicodedata.is_normalized("NFC", full_text):
            hard_errors.append("NON_NFC_OUTPUT")

        hard_errors = sorted(set(hard_errors))
        soft_flags = sorted(set(soft_flags))

        section_id = hashlib.sha256(
            json.dumps([
                doc_meta["sha256"],
                sec["pages"],
                sec_idx
            ]).encode("utf-8")
        ).hexdigest()[:24]

        content_sha256 = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
        provenance = {
            "section_id": section_id,
            "content_sha256": content_sha256,
            "document_sha256": doc_meta["sha256"],
            "source": doc_meta["source"],
            "pdf_path": doc_meta["pdf_path"],
            "start_page": sec["pages"][0],
            "end_page": sec["pages"][-1],
            "pages": sec["pages"],
            "headings": sec["headings"],
            "discontinuities": sec["discontinuities"],
            "source_tiers": sorted(sec["source_tiers"]),
            "candidate_refs": sorted(sec["candidate_refs"])[:8],
            "source_verified": bool(sec["all_source_verified"] and not hard_errors and not sec["unresolved_issues"]),
            "unresolved_issues": sorted(sec["unresolved_issues"]),
            "hard_errors": hard_errors,
            "soft_flags": soft_flags,
            "characters": len(full_text),
            "words": len(full_text.split()),
        }

        fail = bool(hard_errors) or (strict_soft_flags and bool(soft_flags))
        if fail:
            doc_stats["quarantined_sections"] += 1
            quarantined.append({
                "text": full_text,
                "provenance": provenance,
            })
        else:
            doc_stats["accepted_sections"] += 1
            accepted.append({
                "text": full_text,
                "provenance": provenance,
            })

    return accepted, quarantined, doc_stats


def _load_tokenizer(tokenizer_name):
    if not tokenizer_name:
        return None
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(tokenizer_name)
    except Exception as err:
        print(f"WARNING: Could not load tokenizer '{tokenizer_name}': {err}")
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Assemble logical Uzbek CPT sections into 4 balanced JSONL shards."
    )
    parser.add_argument(
        "--mode",
        choices=["final", "pilot-preview"],
        default="final",
        help="'final' exports only validated/unflagged pages; "
             "'pilot-preview' includes corrected candidates for pipeline verification."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output directory for shards and provenance"
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=0,
        help="Optional cap on number of documents (0 = all)"
    )
    parser.add_argument(
        "--strict-soft-flags",
        action="store_true",
        help="Also quarantine sections with soft mixed-script/case-review flags"
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Optional HuggingFace tokenizer name/path for exact token count"
    )
    args = parser.parse_args()

    started = time.perf_counter()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = _load_tokenizer(args.tokenizer)

    quality_map = _load_quality_candidates()
    allowed_statuses = (
        ("validated", "processed", "needs_recovery")
        if (args.mode == "pilot-preview" or quality_map)
        else ("validated", "processed")
    )

    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60) as conn:
        conn.row_factory = sqlite3.Row
        best_candidates = _load_best_candidates(conn)

        placeholders = ",".join("?" for _ in allowed_statuses)
        rows = conn.execute(f"""
            SELECT
                job_id, document_sha256, source, pdf_path,
                page_ids, status, output_path
            FROM correction_jobs
            WHERE status IN ({placeholders})
              AND output_path IS NOT NULL
            ORDER BY document_sha256, rowid
        """, allowed_statuses).fetchall()

    docs = defaultdict(list)
    doc_meta = {}
    for row in rows:
        sha = row["document_sha256"]
        docs[sha].append(dict(row))
        if sha not in doc_meta:
            doc_meta[sha] = {
                "sha256": sha,
                "source": row["source"],
                "pdf_path": row["pdf_path"],
            }

    doc_shas = sorted(docs.keys())
    if args.max_docs > 0:
        doc_shas = doc_shas[:args.max_docs]

    all_accepted = []
    all_quarantined = []
    seen_section_hashes = set()
    seen_row_ids = set()
    global_stats = Counter()
    # Prevent duplicating any section already exported in the 1M milestone checkpoint
    try:
        from uzbek_corpus.pipeline.milestone_exporter import load_previously_exported_sections
        prev_hashes, prev_rids = load_previously_exported_sections()
        seen_section_hashes.update(prev_hashes)
        seen_row_ids.update(prev_rids)
        global_stats["preloaded_previously_exported_sections"] = len(prev_hashes)
    except Exception:
        pass
    source_sections = Counter()
    soft_flag_totals = Counter()
    hard_error_totals = Counter()

    for sha in doc_shas:
        job_rows = docs[sha]
        pages_by_num = {}
        for jrow in job_rows:
            for pid in json.loads(jrow["page_ids"]):
                pg_obj, meta_info = _load_page_record(
                    jrow, pid, best_candidates, quality_map=quality_map, mode=args.mode
                )
                if pg_obj is None:
                    global_stats[meta_info.get("tier", "missing_page_objects")] += 1
                    continue
                pg_copy = dict(pg_obj)
                pg_copy["source_tier"] = meta_info["tier"]
                pg_copy["candidate_ref"] = meta_info.get("candidate_ref")
                pg_copy["source_verified"] = meta_info.get("source_verified", False)
                pg_copy["unresolved_issues"] = meta_info.get("unresolved_issues", [])
                pages_by_num[pid] = pg_copy

        if not pages_by_num:
            continue

        ordered_pages = [pages_by_num[p] for p in sorted(pages_by_num)]
        global_stats["documents_processed"] += 1
        global_stats["pages_loaded"] += len(ordered_pages)

        acc, quar, dstats = assemble_document_sections(
            doc_meta[sha],
            ordered_pages,
            strict_soft_flags=args.strict_soft_flags
        )
        global_stats.update(dstats)

        for s in acc:
            csha = s["provenance"]["content_sha256"]
            rid = s["provenance"].get("row_id")
            if csha in seen_section_hashes or (rid and rid in seen_row_ids):
                global_stats["duplicate_sections_skipped"] += 1
                continue
            seen_section_hashes.add(csha)
            if rid:
                seen_row_ids.add(rid)
            source_sections[doc_meta[sha]["source"]] += 1
            for sf in s["provenance"]["soft_flags"]:
                soft_flag_totals[sf] += 1
            all_accepted.append(s)
        for s in quar:
            for he in s["provenance"]["hard_errors"]:
                hard_error_totals[he] += 1
            all_quarantined.append(s)

    # Write 4 row-balanced JSONL shards (row-count difference <= 1, never split sections)
    shard_paths = [
        out_dir / f"uzbek_corpus_part_{i:02d}.jsonl"
        for i in range(1, NUM_SHARDS + 1)
    ]
    tmp_shard_paths = [p.with_suffix(".jsonl.tmp") for p in shard_paths]
    prov_path = out_dir / "provenance_manifest.jsonl"
    prov_tmp = prov_path.with_suffix(".jsonl.tmp")
    quar_path = out_dir / "quarantine_sections.jsonl"
    quar_tmp = quar_path.with_suffix(".jsonl.tmp")
    report_path = out_dir / "dataset_report.json"

    shard_counts = [0] * NUM_SHARDS
    total_chars = 0
    total_words = 0
    exact_tokens = 0 if tokenizer else None

    shard_files = [p.open("w", encoding="utf-8") for p in tmp_shard_paths]
    try:
        with prov_tmp.open("w", encoding="utf-8") as pf:
            for idx, item in enumerate(all_accepted):
                shard_idx = idx % NUM_SHARDS
                row_idx = shard_counts[shard_idx]
                shard_counts[shard_idx] += 1

                text = item["text"]
                total_chars += len(text)
                total_words += len(text.split())
                if tokenizer is not None:
                    exact_tokens += len(
                        tokenizer.encode(text, add_special_tokens=False)
                    )

                shard_files[shard_idx].write(
                    json.dumps({"text": text}, ensure_ascii=False) + "\n"
                )

                prov = {
                    "shard": shard_paths[shard_idx].name,
                    "row_index": row_idx,
                    **item["provenance"],
                }
                pf.write(json.dumps(prov, ensure_ascii=False) + "\n")
    finally:
        for f in shard_files:
            f.close()

    with quar_tmp.open("w", encoding="utf-8") as qf:
        for item in all_quarantined:
            qf.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Atomic replace
    for tmp, final in zip(tmp_shard_paths, shard_paths):
        tmp.replace(final)
    prov_tmp.replace(prov_path)
    quar_tmp.replace(quar_path)

    diff = (max(shard_counts) - min(shard_counts)) if shard_counts else 0
    assert diff <= 1, f"Shard imbalance: {shard_counts}"

    report = {
        "mode": args.mode,
        "output_dir": str(out_dir),
        "documents_processed": global_stats["documents_processed"],
        "pages_loaded": global_stats["pages_loaded"],
        "accepted_sections": len(all_accepted),
        "quarantined_sections": len(all_quarantined),
        "shard_row_counts": {
            shard_paths[i].name: shard_counts[i]
            for i in range(NUM_SHARDS)
        },
        "max_shard_row_difference": diff,
        "total_characters": total_chars,
        "total_words": total_words,
        "exact_token_count": exact_tokens,
        "tokenizer": args.tokenizer,
        "source_sections": dict(source_sections),
        "processing_stats": dict(global_stats),
        "soft_flag_totals": dict(soft_flag_totals),
        "hard_error_totals": dict(hard_error_totals),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("===== FINAL DATASET ASSEMBLY =====")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
