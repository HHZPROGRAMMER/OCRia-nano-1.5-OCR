#!/usr/bin/env python3
"""V2 export: one natural logical section per row, text only; all metadata in companion files. Exactly-once:
written to final_dataset/v2.partial and renamed atomically (a previous v2 is moved aside, never deleted)."""
import hashlib, json, os, re, shutil, sys, time, unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
import v2_common as C  # noqa: E402
import v2_rules as R  # noqa: E402

MAIN = "uzbek_corpus_active_phase_v2.jsonl"
REASONING = re.compile(r"</?think>|<\|im_start\|>|\bAs an AI\b|\bLet me think\b", re.I)
_tok = None


def count_tokens(texts):
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(str(C.TOKENIZER), local_files_only=True)
    return [len(e) for e in _tok(texts, add_special_tokens=False)["input_ids"]]


def log(m):
    print(f"[v2-export {time.strftime('%H:%M:%S')}] {m}", flush=True)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def split_text(text, verified):
    """Split at verified heading paragraphs only; tiny leading segments are merged forward."""
    if not verified:
        return [text]
    paras = text.split("\n\n")
    heads = {v["text"].strip() for v in verified}
    cuts = [k for k, p in enumerate(paras) if p.strip() in heads and k > 0]
    segs, start = [], 0
    for k in cuts:
        segs.append(paras[start:k])
        start = k
    segs.append(paras[start:])
    out = []
    for s in segs:
        t = "\n\n".join(s)
        if out and C.letters(out[-1]) < 200:
            out[-1] = out[-1] + "\n\n" + t
        else:
            out.append(t)
    return out


def main(workers=12):
    c = C.connect()
    tmp = C.W / "final_dataset" / "v2.partial"
    if tmp.exists():
        shutil.move(str(tmp), str(C.W / "final_dataset" / f"v2.partial.abandoned.{int(time.time())}"))
    tmp.mkdir(parents=True)
    import v2_model as M
    patches = defaultdict(list)
    for tid, ri, kind, det, att in c.execute("SELECT task_id, row_index, kind, detail, attempts FROM model_tasks WHERE state='accepted'"):
        patches[ri].append((tid, kind, json.loads(det), att))
    splits = {ri: json.loads(d) for ri, d in c.execute("SELECT row_index, detail FROM splits")} if \
        c.execute("SELECT name FROM sqlite_master WHERE name='splits'").fetchone() else {}
    reviews = []
    rv = C.W / "checkpoints" / "manual_reviews.sqlite"
    if rv.exists():
        import sqlite3
        reviews = sqlite3.connect(rv).execute("SELECT id, row_index, target, decision, note, ts FROM reviews").fetchall()
    files = {k: open(tmp / k, "w", encoding="utf-8") for k in ("section_provenance.jsonl", "correction_manifest.jsonl",
                                                                "removed_content.jsonl", "unresolved_content.jsonl")}
    fm = open(tmp / MAIN, "wb")
    seen, stats = {}, Counter()
    lang_rows, lang_tok = Counter(), Counter()
    pages_v2, pages_v1 = set(), set()
    pdf_agg = defaultdict(Counter)
    val = Counter()
    disp_v1 = Counter()
    buf = []
    row_out = 0
    pool = ProcessPoolExecutor(workers)

    def flush():
        nonlocal row_out
        need = [k for k, b in enumerate(buf) if b["tokens"] is None]
        texts = [buf[k]["text"] for k in need]
        counts = []
        for chunk in pool.map(count_tokens, [texts[i:i + 2000] for i in range(0, len(texts), 2000)]):
            counts += chunk
        for k, n in zip(need, counts):
            buf[k]["tokens"] = n
        for b in buf:
            t = b.pop("text")
            line = json.dumps({"text": t}, ensure_ascii=False)
            fm.write((line + "\n").encode("utf-8"))
            b["v2_row_index"] = row_out
            files["section_provenance.jsonl"].write(json.dumps(b, ensure_ascii=False) + "\n")
            stats["rows"] += 1
            stats["tokens"] += b["tokens"]
            stats["chars"] += b["chars"]
            lang_rows[b["language"]] += 1
            lang_tok[b["language"]] += b["tokens"]
            pdf_agg[b["document_sha256"]].update(rows=1, tokens=b["tokens"], chars=b["chars"])
            c.execute("UPDATE rows SET state='exported', v2_tokens=COALESCE(v2_tokens,0)+? WHERE row_index=?",
                      (b["tokens"], b["v1_row_index"]))
            row_out += 1
        buf.clear()
        c.commit()

    with open(C.V1 / "section_provenance.jsonl", "rb") as fp:
        for line in fp:
            prov = json.loads(line)
            i = prov["row_index"]
            pages_v1.update((prov["document_sha256"], p) for p in prov["page_ids"])
            r = c.execute("SELECT route, state, disposition, reason, stage_file, stage_off, stage_len, v1_tokens FROM rows "
                          "WHERE row_index=?", (i,)).fetchone()
            route, state, disp, reason, fn, off, ln, v1tok = r
            rec = {}
            if fn:
                with open(C.STAGE / fn, "rb") as f:
                    f.seek(off)
                    rec = json.loads(f.read(ln))
            base = {"v1_row_index": i, "section_id": prov["section_id"], "document_sha256": prov["document_sha256"],
                    "pdf_path": prov["pdf_path"], "source": prov.get("source"), "page_start": prov["page_start"],
                    "page_end": prov["page_end"], "page_ids": prov["page_ids"], "chapter": prov.get("chapter"),
                    "section": prov.get("section"), "subsection": prov.get("subsection"), "heading": prov.get("heading"),
                    "language": prov.get("language_info"), "route": route}
            for x in rec.get("removed", []):
                files["removed_content.jsonl"].write(json.dumps({**{k: base[k] for k in ("v1_row_index", "section_id",
                    "document_sha256", "pdf_path", "page_start", "page_end")}, "v1_paragraph": x["para"], "reason": x["reason"],
                    "route": x["route"], "removed_text": x["text"], "content_sha256": C.sha(x["text"]), "recovery_attempts": 0,
                    "remaining_section_status": "section_kept" if disp in ("unchanged", "modified") else disp}, ensure_ascii=False) + "\n")
                stats[f"removed_fragments:{x['route']}"] += 1
            if disp not in ("unchanged", "modified"):
                v1t = M.v1_text(i)
                files["removed_content.jsonl"].write(json.dumps({**{k: base[k] for k in ("v1_row_index", "section_id",
                    "document_sha256", "pdf_path", "page_start", "page_end")}, "v1_paragraph": None, "reason": reason,
                    "route": route, "removed_text": v1t, "content_sha256": C.sha(v1t), "recovery_attempts": 0,
                    "remaining_section_status": disp}, ensure_ascii=False) + "\n")
                disp_v1[disp] += 1
                stats["removed_sections"] += 1
                continue
            text = rec.get("v2_text") if rec.get("v2_text") is not None else M.v1_text(i)
            applied = []
            for tid, kind, det, att in patches.get(i, []):
                if det.get("fragment") and det.get("corrected") and det["fragment"] in text:
                    text = text.replace(det["fragment"], det["corrected"], 1)
                    applied.append({"task_id": tid, "kind": kind, "source_page": det.get("source_page"),
                                    "image_used": det.get("image_used"), "attempts": att, "thinking": "not_supported_by_backend",
                                    "before": det["fragment"][:3000], "after": det["corrected"][:3000]})
                else:
                    stats["model_patch_superseded_or_not_found"] += 1
            text, n_ap = R.final_apostrophe_pass(text)        # V2-RULES-v1.1 lexical Oʻ/Gʻ/tutuq pass (logged)
            if n_ap:
                stats["final_apostrophe_fixes"] += n_ap
                stats["rows_final_apostrophe_fixed"] += 1
                applied_ap = n_ap
            else:
                applied_ap = 0
            if rec.get("changes") or rec.get("removed") or applied or applied_ap:
                files["correction_manifest.jsonl"].write(json.dumps({"v1_row_index": i, "section_id": base["section_id"],
                    "document_sha256": base["document_sha256"], "route": route, "python_rule_counts": rec.get("change_counts", {}),
                    "python_changes": rec.get("changes", []), "removed": [{"para": x["para"], "reason": x["reason"]} for x in rec.get("removed", [])],
                    "model_patches": applied, "final_apostrophe_fixes": applied_ap}, ensure_ascii=False) + "\n")
            # irrecoverable symbol garbage (>=30% PUA/U+FFFD): remove the paragraph only if the section keeps its meaning,
            # otherwise quarantine the whole section; everything is archived in removed_content.jsonl
            paras_f = text.split("\n\n")
            garbage = [k for k, p in enumerate(paras_f) if len(re.sub(r"\s", "", p)) >= 3 and
                       (len(R.PUA.findall(p)) + p.count("\ufffd")) / len(re.sub(r"\s", "", p)) >= 0.3]
            if garbage:
                attempts = c.execute("SELECT COUNT(*) FROM model_tasks WHERE row_index=? AND state IN ('accepted','rejected','failed')",
                                     (i,)).fetchone()[0]
                kept_t = "\n\n".join(p for k, p in enumerate(paras_f) if k not in garbage)
                lb, la = C.letters(text), C.letters(kept_t)
                ok_keep = la >= 0.8 * lb and la >= min(200, 0.8 * lb) and la > 0
                for k in garbage:
                    files["removed_content.jsonl"].write(json.dumps({**{kk: base[kk] for kk in ("v1_row_index", "section_id",
                        "document_sha256", "pdf_path", "page_start", "page_end")}, "v1_paragraph": None, "reason":
                        "IRRECOVERABLE_SYMBOL_GARBAGE", "route": "CRITICAL", "removed_text": paras_f[k], "content_sha256": C.sha(paras_f[k]),
                        "recovery_attempts": attempts, "remaining_section_status": "section_kept" if ok_keep else "section_quarantined"},
                        ensure_ascii=False) + "\n")
                stats["irrecoverable_fragments_removed"] += len(garbage)
                if ok_keep:
                    text = kept_t
                else:
                    files["removed_content.jsonl"].write(json.dumps({**{kk: base[kk] for kk in ("v1_row_index", "section_id",
                        "document_sha256", "pdf_path", "page_start", "page_end")}, "v1_paragraph": None, "reason":
                        "QUARANTINED_IRRECOVERABLE (removal would destroy the section)", "route": "CRITICAL", "removed_text": text,
                        "content_sha256": C.sha(text), "recovery_attempts": attempts, "remaining_section_status": "quarantined"},
                        ensure_ascii=False) + "\n")
                    disp_v1["quarantined_irrecoverable"] += 1
                    stats["removed_sections"] += 1
                    continue
            stats["rows_model_patched"] += bool(applied)
            stats["model_patches_applied"] += len(applied)
            for f in rec.get("fragments", []):
                if f["severity"] in ("major", "uncertain"):
                    resolved = f["severity"] == "major" and any(a["kind"].endswith(f["code"]) for a in applied)
                    if not resolved:
                        files["unresolved_content.jsonl"].write(json.dumps({"v1_row_index": i, "section_id": base["section_id"],
                            "document_sha256": base["document_sha256"], "pdf_path": base["pdf_path"], "page": f.get("page"),
                            "v1_paragraph": f.get("para"), "code": f["code"], "severity": f["severity"],
                            "evidence_reference": f.get("reference"), "status": "pending_model_recovery" if f["severity"] == "major"
                            else "preserved_for_review", "text_sha256": f.get("text_sha")}, ensure_ascii=False) + "\n")
                        stats[f"unresolved:{f['severity']}"] += 1
            sp = splits.get(i, {})
            segs = split_text(text, sp.get("verified"))
            if len(segs) > 1:
                stats["rows_split"] += 1
                stats["split_segments"] += len(segs)
            unchanged = text == M.v1_text(i) if (not rec.get("v2_text") and not applied and not garbage and not applied_ap) else False
            for k, seg in enumerate(segs):
                if unicodedata.normalize("NFC", seg) != seg:
                    seg = unicodedata.normalize("NFC", seg)
                    stats["export_nfc_applied"] += 1
                    unchanged = False
                if not seg.strip():
                    stats["empty_segments_skipped"] += 1
                    continue
                h = C.sha(seg)
                if h in seen:
                    stats["exact_duplicates_excluded"] += 1
                    files["removed_content.jsonl"].write(json.dumps({**{kk: base[kk] for kk in ("v1_row_index", "section_id",
                        "document_sha256", "pdf_path", "page_start", "page_end")}, "v1_paragraph": None, "reason":
                        f"exact_duplicate_of_v2_row:{seen[h]}", "route": "DUPLICATE", "removed_text": seg[:200],
                        "content_sha256": h, "recovery_attempts": 0, "remaining_section_status": "duplicate"}, ensure_ascii=False) + "\n")
                    continue
                seen[h] = row_out + len(buf)
                # per-row validation
                val["nfc_violations"] += unicodedata.normalize("NFC", seg) != seg
                val["replacement_chars"] += seg.count("\ufffd")
                val["pua_chars"] += len(R.PUA.findall(seg))
                val["metadata_leaks"] += bool(R.LEAK.search(seg))
                val["reasoning_traces"] += bool(REASONING.search(seg))
                val["control_chars"] += len(R.CONTROL.findall(seg))
                buf.append({**base, "split_index": k if len(segs) > 1 else None, "split_of": len(segs) if len(segs) > 1 else None,
                            "disposition": ("split" if len(segs) > 1 else ("unchanged" if unchanged else "modified")),
                            "model_patches": [a["task_id"] for a in applied], "chars": len(seg), "content_sha256": h,
                            "tokens": v1tok if (unchanged and len(segs) == 1) else None, "text": seg})
                pages_v2.update((base["document_sha256"], p) for p in prov["page_ids"])
            disp_v1["split" if len(segs) > 1 else ("unchanged" if unchanged else "modified")] += 1
            if len(buf) >= 20000:
                flush()
                log(f"exported {row_out} rows")
                progress(c, "V2 reconstruction", v1_done=i + 1, rows_written=row_out)
    flush()
    pool.shutdown()
    fm.close()
    for f in files.values():
        f.close()
    # integrity re-read
    errs, n = 0, 0
    with open(tmp / MAIN, "rb") as f:
        for line in f:
            n += 1
            try:
                o = json.loads(line)
                errs += int(list(o) != ["text"] or not o["text"])
            except ValueError:
                errs += 1
    # companions
    with open(tmp / "pdf_manifest.jsonl", "w", encoding="utf-8") as f:
        for line in open(C.V1 / "pdf_manifest.jsonl", encoding="utf-8"):
            m = json.loads(line)
            a = pdf_agg.get(m["document_sha256"], Counter())
            f.write(json.dumps({"document_sha256": m["document_sha256"], "pdf_path": m["pdf_path"], "source": m.get("source"),
                                "pdf_pages": m.get("pdf_pages"), "v1_rows": m.get("rows"), "v1_tokens": m.get("gemma_tokens"),
                                "v2_rows": a["rows"], "v2_tokens": a["tokens"], "v2_chars": a["chars"]}, ensure_ascii=False) + "\n")
    fc = json.loads((c.execute("SELECT value FROM meta WHERE key='finding_counts'").fetchone() or ["{}"])[0])
    routes = dict(c.execute("SELECT route, COUNT(*) FROM rows GROUP BY route"))
    tasks = c.execute("SELECT COUNT(*), SUM(prompt_tokens), SUM(completion_tokens), SUM(reasoning_tokens) FROM model_tasks "
                      "WHERE prompt_tokens IS NOT NULL").fetchone()
    caps = json.loads((c.execute("SELECT value FROM meta WHERE key='model_capabilities'").fetchone() or ["{}"])[0])
    probe_tok = sum((p.get("prompt_tokens") or 0) + (p.get("completion_tokens") or 0) for p in caps.get("probe_requests", []))
    pilot = json.loads((c.execute("SELECT value FROM meta WHERE key='pilot'").fetchone() or ["{}"])[0])
    queue = dict(c.execute("SELECT kind, COUNT(*) FROM model_tasks WHERE state='queued' GROUP BY kind"))
    usage = {"model": "zehnmind-26b-v41", "served_engine_aliases": caps.get("aliases_sharing_engine"),
             "recovery_requests": tasks[0], "recovery_prompt_tokens": tasks[1], "recovery_completion_tokens": tasks[2],
             "reasoning_tokens": tasks[3] or 0, "capability_probe_requests": len(caps.get("probe_requests", [])),
             "capability_probe_tokens": probe_tok, "thinking_mode": "not supported by backend (verified); not simulated",
             "image_input": caps.get("image_input_supported"), "pilot": pilot, "remaining_queue_not_run": queue,
             "remaining_queue_tasks": sum(queue.values()), "qwen_requests": 0,
             "selective_recovery": json.loads((c.execute("SELECT value FROM meta WHERE key='recovery'").fetchone() or ["{}"])[0]),
             "revalidation": json.loads((c.execute("SELECT value FROM meta WHERE key='revalidation'").fetchone() or ["{}"])[0])}
    cov = {"v1_pages_represented": len(pages_v1), "v2_pages_represented": len(pages_v2),
           "pages_lost_with_excluded_or_quarantined_rows": len(pages_v1 - pages_v2),
           "v1_rows": 422771, "v1_row_dispositions": dict(disp_v1), "v1_rows_reconciled": sum(disp_v1.values()),
           "reconciles": sum(disp_v1.values()) == 422771, "v2_rows": stats["rows"], "unique_pdfs_v1": 7678,
           "unique_pdfs_v2": sum(1 for a in pdf_agg.values() if a["rows"])}
    validation = {"rows_checked": stats["rows"], "jsonl_rows_reread": n, "jsonl_integrity_errors": errs, **dict(val),
                  "deterministic_repairs_validated": "digit sequence, NFC and U+FFFD checks per row (failed rows reverted)",
                  "model_patches_validated": "source recall, unsupported words/numbers, script, LaTeX, loops, traces; minimal-patch merge",
                  "human_review": "optional representative sampling; not performed"}
    v1st = json.loads((C.V1 / "dataset_statistics.json").read_text())
    st = {"version": C.VERSION, "rules": R.RULES_VERSION, "dataset": MAIN, "status": "AUTOMATICALLY VERIFIED V2 EXPORT - residual errors measured (residual_errors.json); manual review optional sampling, not performed",
          "rows": stats["rows"], "gemma_tokens": stats["tokens"], "characters": stats["chars"], "bytes": (tmp / MAIN).stat().st_size,
          "tokenizer": {"name": "google/gemma-4-12B", "revision": C.TOKENIZER.name}, "stats": dict(stats),
          "routes": routes, "coverage": cov, "validation": validation, "model_usage": usage}
    comparison = [["Rows", 422771, stats["rows"]], ["Gemma tokens", v1st["gemma_tokens"], stats["tokens"]],
                  ["Characters", v1st["characters"], stats["chars"]], ["Represented source pages", len(pages_v1), len(pages_v2)],
                  ["Unique PDFs", 7678, cov["unique_pdfs_v2"]],
                  ["Errors detected (findings, excl. fixes)", "—", sum(v for k, v in fc.items() if not k.startswith(("fix:", "removed:")))],
                  ["Python repairs (rule applications)", "—", sum(v for k, v in fc.items() if k.startswith("fix:"))],
                  ["ZehnMind fragment repairs applied", "—", stats["model_patches_applied"]],
                  ["Removed fragments", "—", sum(v for k, v in stats.items() if k.startswith("removed_fragments:"))],
                  ["Removed sections (foreign / quarantined)", "—", stats["removed_sections"]],
                  ["Exact duplicate rows excluded", "—", stats["exact_duplicates_excluded"]],
                  ["Unresolved fragments (major / uncertain)", "—", f"{stats['unresolved:major']} / {stats['unresolved:uncertain']}"],
                  ["Model tokens consumed", "—", (tasks[1] or 0) + (tasks[2] or 0) + probe_tok],
                  ["Dataset size (bytes)", v1st["dataset_bytes"], st["bytes"]]]
    st["comparison"] = comparison
    (tmp / "dataset_statistics.json").write_text(json.dumps(st, indent=1, ensure_ascii=False))
    (tmp / "coverage_report.json").write_text(json.dumps(cov, indent=1))
    (tmp / "validation_report.json").write_text(json.dumps(validation, indent=1))
    (tmp / "language_distribution.json").write_text(json.dumps({"rows": dict(lang_rows), "gemma_tokens": dict(lang_tok)}, indent=1))
    (tmp / "error_distribution.json").write_text(json.dumps({"routes": routes, "finding_counts": fc}, indent=1, ensure_ascii=False))
    (tmp / "model_usage.json").write_text(json.dumps(usage, indent=1))
    with open(tmp / "manual_review.jsonl", "w", encoding="utf-8") as f:
        for r in reviews:
            f.write(json.dumps(dict(zip(["id", "v1_row_index", "target", "decision", "note", "ts"], r))) + "\n")
        samp = c.execute("SELECT row_index, route FROM rows WHERE state='exported' AND route IN ('MINOR','MAJOR','UNCERTAIN','CRITICAL') "
                         "ORDER BY (row_index * 2654435761) % 1000003 LIMIT 400").fetchall()
        for ri, route in samp:
            f.write(json.dumps({"v1_row_index": ri, "route": route, "decision": None, "status": "sample_awaiting_review"}) + "\n")
    (tmp / "versions.json").write_text(json.dumps({"dataset": "V2", "pipeline": C.VERSION, "rules": R.RULES_VERSION,
        "input_v1": {"path": str(C.V1 / C.V1_MAIN), "sha256": json.loads(c.execute("SELECT value FROM meta WHERE key='v1_verification'").fetchone()[0])["v1_main_sha256"]},
        "model": "zehnmind-26b-v41", "tokenizer_revision": C.TOKENIZER.name, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1))
    card = f"""# Uzbek Corpus — Active Phase V2 (automatic improvement of ASM-RAW-v1)

**Status: automatically verified export.** Every Python repair and model patch passed independent automatic validation.
Residual errors are measured with the same detectors on V1 and V2 (residual_errors.json); the dataset is not claimed to be
error-free. Manual review is optional representative sampling and has not been performed.

- Rows (one natural logical section each): {stats['rows']:,}
- Gemma-4-12B tokens (pinned revision {C.TOKENIZER.name}): {stats['tokens']:,}
- Characters: {stats['chars']:,}
- Source: original ZehnMind-26B V4.1 correction outputs (V1 = ASM-RAW-v1, unchanged), frozen milestone excluded.

## What changed from V1
- Deterministic, validated repairs ({R.RULES_VERSION}): JSON-escaped LaTeX restoration, Symbol-font PUA decoding, CP1251 mojibake
  decoding, invisible/control characters, NFC, lexicon-verified legacy-font decoding, safe homoglyphs, contextual Uzbek apostrophes
  (U+02BB / U+02BC), double-quote apostrophes, split apostrophes, hard-wrap removal with lexicon hyphenation, whitespace.
- Verified structural removals: standalone page numbers, watermarks, consecutive duplicate paragraphs, pure metadata leaks.
- Critical fragments (metadata leaks, repetition loops, dense corruption) removed to removed_content.jsonl; rows dominated by them quarantined.
- Foreign-language rows and confident foreign prose paragraphs excluded (citations, Uzbek Cyrillic and bilingual material preserved).
- Selective source-grounded ZehnMind V4.1 fragment repairs with the page image attached ({stats['model_patches_applied']:,} validated
  minimal patches applied; per-category gates and stop rules in model_usage.json); remaining MAJOR
  fragments are kept as original model text and listed in unresolved_content.jsonl.
- Long rows split only at headings verified in the PDF typography; exact duplicates removed.

## Known limitations
- Thinking mode is not supported by the deployed backend (verified); model repairs used non-thinking mode.
- {stats['unresolved:major']:,} MAJOR fragments await source-grounded recovery; {stats['unresolved:uncertain']:,} UNCERTAIN fragments are preserved for review.
- Near-duplicates are not removed. Reading order and table semantics are not re-verified against the PDF for unflagged rows.

See README.md, dataset_statistics.json and validation_report.json.
"""
    (tmp / "DATASET_CARD.md").write_text(card)
    (tmp / "README.md").write_text(f"""# V2 dataset files

- `{MAIN}` — training text, one JSON object per line: {{"text": ...}}
- `section_provenance.jsonl` — per V2 row (same order): V1 row, section id, document SHA-256, PDF path, pages, route, disposition, tokens
- `pdf_manifest.jsonl` — per PDF: V1 vs V2 rows/tokens
- `correction_manifest.jsonl` — every Python change (rule, before/after excerpt) and model patch per V1 row
- `removed_content.jsonl` — every removed fragment, excluded/quarantined section and exact duplicate (V1 is retained unchanged)
- `unresolved_content.jsonl` — MAJOR fragments pending model recovery and UNCERTAIN fragments preserved for review
- `coverage_report.json`, `validation_report.json`, `language_distribution.json`, `error_distribution.json`, `model_usage.json`
- `manual_review.jsonl` — recorded review decisions plus a deterministic sample awaiting review
- `versions.json`, `SHA256SUMS`

- `residual_errors.json` — final independent streaming audit: identical detectors on V1 and V2

Automatically verified; residual errors measured; manual review optional (not performed). Workspace: {C.W}
""")
    import v2_final_audit as FA
    progress(c, "final independent audit", v1_done=422771, rows_written=row_out)
    log("final independent streaming audit (V1 vs V2)")
    resid = FA.compare(str(C.V1 / C.V1_MAIN), str(tmp / MAIN))
    (tmp / "residual_errors.json").write_text(json.dumps(resid, indent=1, ensure_ascii=False))
    c.execute("INSERT OR REPLACE INTO meta VALUES ('residual', ?)", (json.dumps(resid),))
    c.commit()
    names = sorted(p.name for p in tmp.iterdir() if p.is_file())
    with open(tmp / "SHA256SUMS", "w") as f:
        for nm in names:
            f.write(f"{sha_file(tmp / nm)}  {nm}\n")
    if C.OUT.exists():
        shutil.move(str(C.OUT), str(C.OUT.parent / f"v2.previous.{int(time.time())}"))
    os.replace(tmp, C.OUT)
    exp = {"status": "exported (automatic; not human-approved)", "rows": stats["rows"], "gemma_tokens": stats["tokens"],
           "characters": stats["chars"], "bytes": st["bytes"], "integrity_errors": errs, "nfc_violations": val["nfc_violations"],
           "reasoning_traces": val["reasoning_traces"], "comparison": comparison, "validation": validation,
           "manual_review": "optional sampling (not performed)", "path": str(C.OUT / MAIN), "stats": dict(stats)}
    c.execute("INSERT OR REPLACE INTO meta VALUES ('export', ?)", (json.dumps(exp),))
    c.commit()
    log(json.dumps({k: exp[k] for k in ("rows", "gemma_tokens", "characters", "bytes", "integrity_errors")}))


def progress(c, phase, **kw):
    c.execute("INSERT OR REPLACE INTO meta VALUES ('export_progress', ?)",
              (json.dumps({"phase": phase, "v1_total": 422771, "updated": time.time(), **kw}),))
    c.commit()


def stage(name):
    c = C.connect()
    st = json.loads((c.execute("SELECT value FROM meta WHERE key='pipeline'").fetchone() or ["{}"])[0])
    hist = st.get("history", [])
    hist.append({"stage": name, "t": time.time()})
    c.execute("INSERT OR REPLACE INTO meta VALUES ('pipeline', ?)", (json.dumps({"stage": name, "since": time.time(),
                                                                                   "history": hist[-40:]}),))
    c.commit()
    log(f"STAGE {name}")


def complete_partial():
    """Finish an export interrupted after the dataset files were written (final audit, residual report, checksums,
    atomic activation). No re-tokenization: counts come from the partial's own dataset_statistics.json."""
    c = C.connect()
    tmp = C.W / "final_dataset" / "v2.partial"
    st = json.loads((tmp / "dataset_statistics.json").read_text())
    n = errs = 0
    with open(tmp / MAIN, "rb") as f:
        for line in f:
            n += 1
            o = json.loads(line)
            errs += int(list(o) != ["text"] or not o["text"])
    if n != st["rows"] or errs:
        sys.exit(f"partial export inconsistent: {n} rows vs {st['rows']}, {errs} integrity errors; not activating")
    progress(c, "final independent audit", v1_done=422771, rows_written=n)
    import v2_final_audit as FA
    resid = FA.compare(str(C.V1 / C.V1_MAIN), str(tmp / MAIN))
    (tmp / "residual_errors.json").write_text(json.dumps(resid, indent=1, ensure_ascii=False))
    c.execute("INSERT OR REPLACE INTO meta VALUES ('residual', ?)", (json.dumps(resid),))
    progress(c, "checksums", v1_done=422771, rows_written=n)
    with open(tmp / "SHA256SUMS", "w") as f:
        for nm in sorted(p.name for p in tmp.iterdir() if p.is_file() and p.name != "SHA256SUMS"):
            f.write(f"{sha_file(tmp / nm)}  {nm}\n")
    if C.OUT.exists():
        shutil.move(str(C.OUT), str(C.OUT.parent / f"v2.previous.{int(time.time())}"))
    os.replace(tmp, C.OUT)
    exp = {"status": "exported (automatic verification; manual review optional)", "rows": st["rows"], "gemma_tokens": st["gemma_tokens"],
           "characters": st["characters"], "bytes": st["bytes"], "integrity_errors": 0, "comparison": st.get("comparison"),
           "validation": st.get("validation"), "stats": st.get("stats"), "path": str(C.OUT / MAIN), "completed_from_partial": True}
    c.execute("INSERT OR REPLACE INTO meta VALUES ('export', ?)", (json.dumps(exp),))
    progress(c, "activated", v1_done=422771, rows_written=n)
    log(json.dumps({k: exp[k] for k in ("rows", "gemma_tokens", "characters", "bytes")}))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--stage":
        stage(sys.argv[2])
    elif "--complete-partial" in sys.argv:
        complete_partial()
    else:
        main()
