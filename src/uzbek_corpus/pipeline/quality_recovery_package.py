"""Candidate dataset packaging for QR-v1 (separate from every delivered dataset).

Writes under QR_ROOT/final_dataset/candidate_<rules>_<timestamp>/:
  uzbek_qr_candidate.jsonl      one validated logical section per row: {"id", "text"}
  section_provenance.jsonl      provenance per row (same order and id)
  held_sections.jsonl           sections not included, with the reason
  manifest.json                 counts, exact tokens (pinned tokenizer), SHA-256 of every file
and exports the unresolved queue and the excluded-content archive. Status is always
CANDIDATE_NOT_TRAINING_READY: promotion needs source review outside this tool.
"""

import hashlib
import json
import sqlite3
import time
import unicodedata
from collections import Counter
from pathlib import Path

from uzbek_corpus.pipeline import quality_recovery as qr
from uzbek_corpus.pipeline.quality_recovery_worker import CKPT, ROOT, read_record

TOKENIZER = Path("/home/intern/.cache/huggingface/hub/models--google--gemma-4-12B/snapshots/"
                 "1a2c7729392586f5ecddae8807ee2ef741eabb9a")
CRITICAL_RE = qr.re.compile(r"[\ufffd\ue000-\uf8ff]|[іґІµЈ¤Ґ]|[A-Za-z][\u0400-\u04ff]|[\u0400-\u04ff][A-Za-z]")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER), local_files_only=True)
    conn = sqlite3.connect(f"file:{CKPT}?mode=ro", uri=True, timeout=60)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = ROOT / "final_dataset" / f"candidate_active_{qr.RULES_VERSION}_{stamp}"
    out.mkdir(parents=True)
    staging = ROOT / "final_dataset" / "staging"
    counts, langs, held_reasons = Counter(), Counter(), Counter()
    pages = set()
    tokens = 0
    with open(out / "uzbek_qr_candidate.jsonl", "w", encoding="utf-8") as fj, \
            open(out / "section_provenance.jsonl", "w", encoding="utf-8") as fp, \
            open(out / "held_sections.jsonl", "w", encoding="utf-8") as fh:
        q = ("SELECT section_id, doc_sha, status, reason, shard, offset, length FROM sections s "
             "JOIN documents d USING(doc_sha) WHERE d.complete=1 AND s.scope='active' ORDER BY doc_sha, idx")
        for sid, doc, status, reason, shard, off, ln in conn.execute(q):
            rec = read_record(staging, shard, off, ln)
            text = unicodedata.normalize("NFC", rec["text"]).strip()
            if status == "candidate" and CRITICAL_RE.search(text):
                status, reason = "held", "critical_unicode_in_package_check"
            if status == "candidate" and len(qr.words(text)) < 3:
                status, reason = "held", "too_short"
            counts[status] += 1
            if status != "candidate":
                held_reasons[reason or status] += 1
                fh.write(json.dumps({"id": sid, "doc_sha": doc, "pages": rec["pages"], "status": status,
                                     "reason": reason, "page_statuses": rec["page_statuses"]}, ensure_ascii=False) + "\n")
                continue
            n_tok = len(tok(text, add_special_tokens=False)["input_ids"])
            tokens += n_tok
            langs[rec["language"]] += 1
            pages.update((doc, p) for p in rec["pages"])
            fj.write(json.dumps({"id": sid, "text": text}, ensure_ascii=False) + "\n")
            fp.write(json.dumps({"id": sid, "doc_sha": doc, "pdf": rec["pdf"], "source": rec["source"],
                                 "pages": rec["pages"], "heading": rec["heading"], "language": rec["language"],
                                 "page_statuses": rec["page_statuses"], "text_sha256": qr.sha256_bytes(text.encode()),
                                 "tokens": n_tok, "rules": rec["rules"]}, ensure_ascii=False) + "\n")
    # unresolved queue and excluded archive (pointers + reasons; text stays in repaired_outputs shards)
    qdir, xdir = ROOT / "recovery_queue", ROOT / "excluded_content"
    with open(qdir / f"unresolved_active_{stamp}.jsonl", "w", encoding="utf-8") as f:
        for doc, page, reason, ev in conn.execute(
                "SELECT q.doc_sha, q.page, q.reason, q.evidence FROM queue q JOIN pages p USING(doc_sha, page) "
                "WHERE p.scope='active' ORDER BY q.doc_sha, q.page"):
            pdf, shard, off, ln = conn.execute("SELECT pdf, shard, offset, length FROM pages WHERE doc_sha=? AND page=?",
                                               (doc, page)).fetchone()
            f.write(json.dumps({"doc_sha": doc, "page": page, "pdf": pdf, "reason": reason, "record": [shard, off, ln],
                                "evidence": json.loads(ev), "next_step": "local review or approved guarded V4.1 recovery"},
                               ensure_ascii=False) + "\n")
    with open(xdir / f"excluded_active_{stamp}.jsonl", "w", encoding="utf-8") as f:
        for doc, page, reason, lang in conn.execute(
                "SELECT x.doc_sha, x.page, x.reason, x.language FROM excluded x JOIN pages p USING(doc_sha, page) "
                "WHERE p.scope='active' ORDER BY 1, 2"):
            pdf, shard, off, ln = conn.execute("SELECT pdf, shard, offset, length FROM pages WHERE doc_sha=? AND page=?",
                                               (doc, page)).fetchone()
            f.write(json.dumps({"doc_sha": doc, "page": page, "pdf": pdf, "reason": reason, "language": lang,
                                "record": [shard, off, ln]}, ensure_ascii=False) + "\n")
    files = {p.name: {"bytes": p.stat().st_size, "sha256": _sha(p)} for p in sorted(out.glob("*.jsonl"))}
    manifest = {
        "status": "CANDIDATE_NOT_TRAINING_READY",
        "scope": "active correction phase only; frozen 1M milestone pages excluded by exact (document_sha256, page)",
        "sections_crossing_frozen_boundary_held": sum(v for k, v in held_reasons.items()
                                                      if k and "crosses_frozen_milestone_boundary" in k),
        "rules": qr.RULES_VERSION, "created_utc": stamp,
        "inclusion": "sections whose every page is validated against the PDF text layer or source-verified, "
                     "in documents with no pending correction jobs; no sections bordering missing pages",
        "sections": dict(counts), "candidate_rows": counts["candidate"], "candidate_pages": len(pages),
        "candidate_tokens": tokens, "tokenizer": {"name": "google/gemma-4-12B", "revision": TOKENIZER.name},
        "languages": dict(langs), "held_reasons": dict(held_reasons.most_common()),
        "files": files, "unresolved_queue": f"recovery_queue/unresolved_active_{stamp}.jsonl",
        "excluded_archive": f"excluded_content/excluded_active_{stamp}.jsonl",
        "model_requests": 0,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(json.dumps({k: manifest[k] for k in ("candidate_rows", "candidate_pages", "candidate_tokens", "sections")}))
    return out
