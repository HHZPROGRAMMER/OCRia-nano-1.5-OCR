import argparse
import hashlib
import json
import re
import sqlite3
import time
import unicodedata

from collections import Counter, defaultdict
from pathlib import Path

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

ROOT = Path("/mnt/external_ssd/OCR_llama_index")
DB = ROOT / "checkpoints/qwen_production_v7_4pages.sqlite"
DEFAULT_OUTPUT = ROOT / "final_dataset"

NUM_SHARDS = 4
TERMINAL_PUNCT = set(".!?…»\"”):;")

HARD_CORRUPTION_FLAGS = {
    "REPLACEMENT_CHARACTER",
    "PRIVATE_USE_CHARACTER",
    "INVALID_CONTROL_CHARACTER",
    "UNBALANCED_DISPLAY_MATH",
    "UNBALANCED_INLINE_MATH",
    "UNBALANCED_MATH_BRACES",
    "UNBALANCED_LATEX_ENVIRONMENT",
    "FORMULA_UNICODE_CORRUPTION",
    "EMPTY_FORMULA_BLOCK",
    "EMPTY_MATH_EXPRESSION",
}


def _load_best_candidates(conn):
    """
    Load accepted recovery candidates from candidate_decisions (preferring
    acceptance_v2 over acceptance_v1). Returns {(job_id, page): path_str}.
    """
    best = {}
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
        """).fetchall()
    except sqlite3.OperationalError:
        return best

    priority = {"acceptance_v1": 1, "acceptance_v2": 2}
    chosen_prio = {}

    for ver, job_id, page, decision, sel_kind, details_json in rows:
        key = (job_id, page)
        prio = priority.get(ver, 0)
        if prio < chosen_prio.get(key, -1):
            continue
        details = json.loads(details_json)
        cand_path = None
        if ver == "acceptance_v2":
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
            }
            chosen_prio[key] = prio

    return best


def _load_page_record(job_row, page_id, best_candidates):
    """
    Load a single page dict {page, blocks, continues_from_previous, continues_to_next}
    using the best selected recovery candidate if available, else main correction output.
    """
    cand = best_candidates.get((job_row["job_id"], page_id))
    source_kind = job_row["status"]

    if cand:
        data = json.loads(Path(cand["path"]).read_text(encoding="utf-8"))
        corrected = data.get("corrected", {})
        pages = corrected.get("pages", [])
        match = next((p for p in pages if p["page"] == page_id), None)
        if match:
            return match, f"{cand['engine_version']}:{cand['decision']}"

    out_path = job_row["output_path"]
    if not out_path or not Path(out_path).is_file():
        return None, "missing_output"

    data = json.loads(Path(out_path).read_text(encoding="utf-8"))
    corrected = data.get("corrected", {})
    match = next((p for p in corrected.get("pages", []) if p["page"] == page_id), None)
    return match, f"correction:{source_kind}"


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

        cleaned_pages.append({
            "page": pg["page"],
            "blocks": new_blocks,
            "continues_from_previous": bool(pg.get("continues_from_previous", False)),
            "continues_to_next": bool(pg.get("continues_to_next", False)),
            "source_tier": pg.get("source_tier", "unknown"),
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

            # Start a new logical section on a heading when current section already has body content
            if btype == "heading":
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

        provenance = {
            "section_id": section_id,
            "document_sha256": doc_meta["sha256"],
            "source": doc_meta["source"],
            "pdf_path": doc_meta["pdf_path"],
            "start_page": sec["pages"][0],
            "end_page": sec["pages"][-1],
            "pages": sec["pages"],
            "headings": sec["headings"],
            "discontinuities": sec["discontinuities"],
            "source_tiers": sorted(sec["source_tiers"]),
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

    allowed_statuses = (
        ("validated", "processed")
        if args.mode == "final"
        else ("validated", "processed", "needs_recovery")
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
    global_stats = Counter()
    source_sections = Counter()
    soft_flag_totals = Counter()
    hard_error_totals = Counter()

    for sha in doc_shas:
        job_rows = docs[sha]
        pages_by_num = {}
        for jrow in job_rows:
            for pid in json.loads(jrow["page_ids"]):
                pg_obj, tier = _load_page_record(jrow, pid, best_candidates)
                if pg_obj is None:
                    global_stats["missing_page_objects"] += 1
                    continue
                pg_copy = dict(pg_obj)
                pg_copy["source_tier"] = tier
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
            source_sections[doc_meta[sha]["source"]] += 1
            for sf in s["provenance"]["soft_flags"]:
                soft_flag_totals[sf] += 1
        for s in quar:
            for he in s["provenance"]["hard_errors"]:
                hard_error_totals[he] += 1

        all_accepted.extend(acc)
        all_quarantined.extend(quar)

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
