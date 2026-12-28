"""Active-phase section assembly (ASM-v1): every corrected page -> logical sections -> tiered JSONL.

Inputs (read-only): QR page records (best verified candidate per active page, QR-v1.3), the
zero-token OCR rebuild for pages whose correction failed (failure_recovery/ocr_fallback.jsonl),
the no-output classification, the frozen milestone membership, and the production checkpoint.
No model requests.

Per document (by PDF SHA-256, pages in physical order):
  running headers dropped, captions/false headings demoted, formulas kept as LaTeX, tables merged
  across pages when the column structure matches, paragraphs joined across pages only when the
  previous page ends mid-sentence, sections split at genuine headings with a chapter/section/
  subsection context, and forced breaks at missing pages and at the frozen-milestone boundary.

Section tiers: accepted | review_required | held | quarantine | excluded | cross_boundary.
"""
import hashlib
import json
import re
import unicodedata
from collections import Counter

from uzbek_corpus.pipeline import quality_recovery as qr
from uzbek_corpus.pipeline.milestone_exporter import classify_section_language
from uzbek_corpus.validators.text_normalizer import detect_repeated_running_headers

VERSION = "ASM-v1"
GOOD = {"validated", "source_verified"}
MODEL_FAILURE = {"CONTENT_OMISSION", "UNSUPPORTED_ADDITION", "REPETITION_LOOP", "EMPTY_OUTPUT",
                 "SCRIPT_CHANGED", "REPEATED_PARAGRAPH", "LABEL_LEAK"}
HARD_RESIDUAL = {"RESIDUAL_CORRUPTION"}  # legacy residue is judged on the section text by density below
CAPTION_RE = re.compile(r"^(?:Rasm|Расм|Jadval|Жадвал|Chizma|Чизма|Diagramma|Диаграмма|Fig\.?|Figure|Table|"
                        r"Схема|Sxema|Таблица|Рис\.?)\s*[-.№]?\s*\d", re.I)
EQ_NUMBER_RE = re.compile(r"^\(?\s*\d+(?:[.,]\d+)*\s*\)?$")
CHAPTER_RE = re.compile(r"^(?:(?:\d+|[IVXLCDM]+)\s*[-–.]?\s*)?(?:bob|боб|qism|қисм|глава|раздел|часть|chapter|part|"
                        r"bo[ʻ'‘`]?lim|бўлим|mavzu|мавзу)\b|^(?:bob|боб|глава|qism|қисм|bo[ʻ'‘`]?lim|бўлим)\s*[-–.]?\s*(?:\d+|[IVXLCDM]+)",
                        re.I)
SUB_RE = re.compile(r"^(?:\d+\.\d+(?:\.\d+)*\.?|§\s*\d+(?:\.\d+)*|\d+\.\d+-§)\s")
LATEX_RE = re.compile(r"\\[A-Za-z]+|[_^]\{")
INTERNAL_LABEL_RE = re.compile(r"\[(?:PARAGRAPH|HEADING|FORMULA|TABLE|LIST|CAPTION|FOOTNOTE)\]|^PAGE \d+$|QUALITY FLAGS",
                               re.M)
CRITICAL_TEXT_RE = re.compile(r"[\ufffd\ue000-\uf8ff]|\\n(?![a-z]{2})|\"blocks\"\s*:")
LEGACY_RE = re.compile(r"[іґІµЈ¤Ґ]")
MOJIBAKE_RE = re.compile(r"[\u00c0-\u00ff]{3,}")
MIXED_RE = re.compile(r"[A-Za-z][\u0400-\u04ff]|[\u0400-\u04ff][A-Za-z]")
TIER_RANK = {"accepted": 0, "review_required": 1, "cross_boundary": 2, "held": 3, "quarantine": 4, "excluded": 5}


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- page classes
def page_class(rec):
    """good | soft | critical | foreign | empty, with the reasons (from QR evidence, not re-guessed)."""
    st = rec["status"]
    val = rec.get("validation") or {}
    residual = set(val.get("residual") or [])
    codes = {f["code"] for f in rec.get("found", []) if f.get("severity") == "critical"}
    if st == "excluded_foreign":
        return "foreign", [rec.get("language") or "foreign"]
    if st in GOOD:
        return "good", []
    hard = sorted(residual & HARD_RESIDUAL)
    failures = sorted(codes & MODEL_FAILURE) if rec.get("method") != "source_recovered" else []
    if hard or failures:
        return "critical", hard + failures
    reasons = [st] + sorted(residual)
    return "soft", reasons


# ----------------------------------------------------------------------------- block rendering
def render_block(b, raw=False):
    if raw:  # raw mode: the model's block text exactly, only edge whitespace trimmed; no NFC, no formula markup
        return (b.get("text") or "").strip()
    t = unicodedata.normalize("NFC", b.get("text") or "").strip()
    if not t:
        return ""
    if b.get("type") == "formula" and LATEX_RE.search(t) and not t.startswith("$"):
        return f"$$\n{t}\n$$"
    return t


PAGE_NUM_EDGE_RE = re.compile(r"^(?P<a>\d{1,4})(?=\s|$)|\s(?P<b>\d{1,4})$")


def is_running_number_line(text, printed):
    """A short edge line that starts or ends with the expected printed page number."""
    t = text.strip()
    if len(qr.words(t)) > 6 or CHAPTER_RE.search(t) or SUB_RE.search(t):
        return False
    return bool(re.match(rf"^{printed}(?:\s|$)", t) or re.search(rf"\s{printed}$", t) or t == str(printed))


def heading_level(text):
    if CHAPTER_RE.search(text):
        return 1
    if SUB_RE.search(text):
        return 3
    return 2


def real_heading(text, headers):
    t = text.strip()
    if not t or len(t) > 200 or t in headers:
        return False
    if t[:1].islower() or t.endswith((",", ";")) or EQ_NUMBER_RE.match(t) or CAPTION_RE.match(t):
        return False
    return len(qr.words(t)) >= 1


def _table_cols(t):
    first = t.strip().split("\n", 1)[0]
    return first.count("|") - 1 if first.startswith("|") else -1


def merge_tables(left, right):
    """Append a table continued on the next page; a repeated header row is dropped, nothing invented."""
    l_lines, r_lines = left.rstrip().split("\n"), right.strip().split("\n")
    if len(r_lines) >= 2 and re.fullmatch(r"\|?[\s:\-|]+\|?", r_lines[1]) and r_lines[0].strip() == l_lines[0].strip():
        r_lines = r_lines[2:]
    elif len(r_lines) >= 2 and re.fullmatch(r"\|?[\s:\-|]+\|?", r_lines[1]):
        r_lines = [r_lines[0]] + r_lines[2:]  # header-looking first row is data here: keep it, drop the rule
    return "\n".join(l_lines + r_lines)


# ----------------------------------------------------------------------------- document assembly
def assemble_document(doc_sha, page_kinds, records, pdf, source, frozen_pages=(), raw=False):
    """page_kinds: {page: kind} for every page of the document known to any phase, kind in
    active | rebuilt | blank | missing | frozen.  records: {page: QR-style record} for active/rebuilt.
    Returns (sections, page_sections, stats)."""
    pages_sorted = sorted(page_kinds)
    blocks_by_page = {p: records[p].get("blocks", []) for p in pages_sorted if p in records}
    headers = detect_repeated_running_headers([blocks_by_page[p] for p in sorted(blocks_by_page)])
    head_count = Counter(b["text"].strip() for p in blocks_by_page for b in blocks_by_page[p]
                         if b.get("type") == "heading")
    rep_heads = {h for h, n in head_count.items() if n >= 4 and len(blocks_by_page) >= 8}
    # Running heads that change per page (dictionary guide words "Нев — Ней 5", "8 Heo Heo") carry the printed
    # page number; find the document's printed-minus-physical offset and drop edge lines that match it.
    offsets = Counter()
    for p, bl in blocks_by_page.items():
        for b in bl[:2] + bl[-2:]:
            for m in PAGE_NUM_EDGE_RE.finditer((b.get("text") or "").strip()):
                offsets[int(m.group("a") or m.group("b")) - p] += 1
    off, hits = offsets.most_common(1)[0] if offsets else (None, 0)
    page_offset = off if hits >= max(3, 0.3 * len(blocks_by_page)) else None
    stats = Counter()
    removed = []  # raw mode: every structurally removed line is reported, never silently lost
    sections, cur = [], None
    ctx = {1: None, 2: None, 3: None}

    def new_section(start_flags):
        return {"units": [], "pages": set(), "flags": set(start_flags), "heading": None,
                "chapter": ctx[1], "section": ctx[2], "subsection": ctx[3], "starts_with_heading": False}

    def close(end_flags=()):
        nonlocal cur
        if cur and (cur["units"] or cur["flags"]):
            cur["flags"] |= set(end_flags)
            sections.append(cur)
        cur = None

    pending_break = set()
    last_page_with_content = None
    for p in pages_sorted:
        kind = page_kinds[p]
        if kind in ("missing", "frozen", "absent"):
            close({f"gap_after:{kind}:{p}"})
            pending_break.add(f"gap_before:{kind}:{p}")
            continue
        if kind == "blank" or p not in records:
            continue
        rec = records[p]
        cls, why = page_class(rec)
        blocks = list(rec.get("blocks", []))
        for i, b in enumerate(blocks):
            t = (b.get("text") or "").strip()
            edge = i in (0, len(blocks) - 1)
            if edge and (t in headers or (b.get("type") == "heading" and t in rep_heads)
                         or (page_offset is not None and is_running_number_line(t, p + page_offset))):
                stats["RUNNING_HEADER_DROPPED"] += 1
                removed.append({"page": p, "block": i, "type": b.get("type"), "text": t})
                continue
            btype = b.get("type")
            if btype == "heading" and not real_heading(t, headers):
                btype = "caption" if CAPTION_RE.match(t) else "paragraph"
                stats["HEADING_DEMOTED"] += 1
            text = render_block({**b, "type": btype}, raw)
            if not text:
                continue
            if btype == "heading":
                lvl = heading_level(text)
                if cur is None or any(u["type"] != "heading" for u in cur["units"]):
                    close()
                    for k in range(lvl, 4):
                        ctx[k] = None
                    ctx[lvl] = text
                    cur = new_section(pending_break)
                    pending_break = set()
                    cur["starts_with_heading"] = True
                else:
                    for k in range(lvl, 4):
                        ctx[k] = None
                    ctx[lvl] = text
                cur["chapter"], cur["section"], cur["subsection"] = ctx[1], ctx[2], ctx[3]
                cur["heading"] = cur["heading"] or text
                cur["units"].append({"type": "heading", "text": text, "pages": {p}, "cls": cls, "why": why})
                cur["pages"].add(p)
                continue
            if cur is None:
                cur = new_section(pending_break)
                pending_break = set()
            prev = cur["units"][-1] if cur["units"] else None
            first_on_page = p not in cur["pages"] or (prev and max(prev["pages"]) < p)
            if prev and first_on_page and last_page_with_content == p - 1 and max(prev["pages"]) == p - 1:
                if prev["type"] == "paragraph" and btype == "paragraph" and not prev["text"].rstrip().endswith(qr.TERMINAL) \
                        and (text[:1].islower() or (rec.get("continues_from_previous") and records.get(p - 1, {}).get("continues_to_next"))):
                    left = prev["text"].rstrip()
                    if re.search(r"\w-$", left) and re.match(r"\w", text):
                        merged, how = qr._join_hyphen(left, text)
                        how = "CROSS_PAGE_WORD_JOIN" if how == "joined" else "CROSS_PAGE_HYPHEN_KEPT_JOIN"
                    else:
                        merged, how = left + " " + text, "CROSS_PAGE_SENTENCE_JOIN"
                    stats["CROSS_PAGE_SENTENCE_JOIN" if how == "CROSS_PAGE_HYPHEN_KEPT_JOIN" else how] += 1
                    cur.setdefault("joins", []).append({"page": p, "how": how})
                    prev.update(text=merged, pages=prev["pages"] | {p}, why=sorted(set(prev["why"]) | set(why)))
                    prev["cls"] = max(prev["cls"], cls, key=["good", "soft", "foreign", "critical"].index)
                    cur["pages"].add(p)
                    continue
                if prev["type"] == "table" and btype == "table" and _table_cols(prev["text"]) == _table_cols(text) > 0:
                    prev.update(text=merge_tables(prev["text"], text), pages=prev["pages"] | {p})
                    stats["CROSS_PAGE_TABLE_MERGE"] += 1
                    cur.setdefault("joins", []).append({"page": p, "how": "CROSS_PAGE_TABLE_MERGE"})
                    cur["pages"].add(p)
                    continue
            cur["units"].append({"type": btype, "text": text, "pages": {p}, "cls": cls, "why": why})
            cur["pages"].add(p)
        if cur and p in cur["pages"]:
            last_page_with_content = p
    close()

    out, page_sections = [], {}
    for idx, s in enumerate(sections):
        units = [u for u in s["units"] if u["text"].strip()]
        pages = sorted({q for u in units for q in u["pages"]}) or sorted(s["pages"])
        text = "\n\n".join(u["text"] for u in units).strip()
        if not raw:
            text = unicodedata.normalize("NFC", text)
        body = [u for u in units if u["type"] != "heading"]
        page_cls = Counter()
        reasons = set()
        for u in units:
            page_cls[u["cls"]] += 1
            reasons.update(u["why"])
        gaps = sorted(f for f in s["flags"] if f.startswith("gap_"))
        # A clean heading start is not affected by a gap before it.
        effective = [g for g in gaps if not (g.startswith("gap_before") and s["starts_with_heading"])]
        frozen_edge = [g for g in effective if ":frozen:" in g]
        missing_edge = [g for g in effective if ":missing:" in g or ":absent:" in g]
        flags = set()
        if CRITICAL_TEXT_RE.search(text):
            flags.add("critical_text_pattern")
        if INTERNAL_LABEL_RE.search(text):
            flags.add("internal_label_leak")
        legacy = len(LEGACY_RE.findall(text))
        if (legacy >= 3 and legacy * 2000 >= len(text)) or len(MOJIBAKE_RE.findall(text)) >= 2:
            flags.add("legacy_font_residue")
        elif legacy:
            reasons.add("legacy_char_minor")
        if MIXED_RE.search(text):
            reasons.add("mixed_script_adjacency")
        lang = classify_section_language(text) if text else {"language": "empty", "is_foreign": False}
        if text and not lang.get("is_foreign") and (lf := qr.latin_foreign(text)):
            lang = {"language": lf, "is_foreign": True}

        if not body and not missing_edge and not frozen_edge:
            tier, why = "excluded", ["heading_only"]
        elif lang.get("is_foreign") or (page_cls and set(page_cls) == {"foreign"}):
            tier, why = "excluded", [f"foreign:{lang.get('language')}"]
        elif page_cls["critical"] or flags & {"critical_text_pattern", "internal_label_leak", "legacy_font_residue"}:
            tier, why = "quarantine", sorted(flags) + sorted(r for r in reasons if r in MODEL_FAILURE | HARD_RESIDUAL)
        elif frozen_edge:
            tier, why = "cross_boundary", frozen_edge + missing_edge
        elif missing_edge or not body:
            tier, why = "held", missing_edge or ["no_body_before_gap"]
        elif page_cls["soft"] or reasons - {"legacy_char_minor"}:
            tier, why = "review_required", sorted(reasons)
        else:
            tier, why = "accepted", []
        sid = sha(f"{doc_sha}:{pages[0] if pages else 0}:{idx}:{VERSION}")[:24]
        rec = {"section_id": sid, "document_sha256": doc_sha, "pdf_path": pdf, "source": source, "idx": idx,
               "chapter": s["chapter"], "section": s["section"], "subsection": s["subsection"],
               "heading": s["heading"], "page_start": pages[0] if pages else None,
               "page_end": pages[-1] if pages else None, "page_ids": pages,
               "phases": ["active"], "language": lang.get("language"), "tier": tier, "tier_reasons": why,
               "unresolved_flags": sorted(reasons), "gap_flags": gaps,
               "assembly_policy": "heading_sections" if s["starts_with_heading"] or s["heading"] else "no_heading_unit",
               "page_classes": dict(page_cls), "block_types": dict(Counter(u["type"] for u in units)),
               "chars": len(text), "content_sha256": sha(text), "version": VERSION, "text": text}
        if raw:
            rec["cross_page_joins"] = s.get("joins", [])
            rec["starts_with_heading"] = s["starts_with_heading"]
        out.append(rec)
        for q in pages:
            page_sections.setdefault(q, []).append(sid)
    stats = dict(stats)
    if raw:
        stats["_removed"] = removed
    return out, page_sections, stats
