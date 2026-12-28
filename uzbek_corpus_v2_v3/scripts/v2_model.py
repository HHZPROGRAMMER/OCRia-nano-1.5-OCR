#!/usr/bin/env python3
"""V2 selective source-grounded ZehnMind-26B V4.1 fragment recovery (pilot-first, bounded, resumable).

Only MAJOR fragments with trustworthy source evidence are eligible. Each task = the smallest located fragment
(page-level: the row's paragraphs that belong to one physical page; paragraph-level: one paragraph). Evidence:
the PDF text layer of that page, plus the rendered page image for formula/symbol tasks (image input verified).
Thinking mode is NOT used: the backend was verified not to produce reasoning (see model_capabilities).
Every returned fragment is validated independently against the source before the patch is accepted.
At most 2 attempts per task; no fallback models; guarded session with file-backed leases."""
import argparse, base64, json, random, re, sys, threading, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
import v2_common as C  # noqa: E402
import v2_rules as R  # noqa: E402

PAGE_CODES = {"CONTENT_OMISSION", "UNSUPPORTED_ADDITION", "NUMBER_MISMATCH", "SCRIPT_CHANGED"}
PARA_CODES = {"PRIVATE_USE_AREA", "LATEX_INVALID", "MOJIBAKE", "REPLACEMENT_CHAR", "LEGACY_FONT_RESIDUE"}
VISUAL = {"PRIVATE_USE_AREA", "LATEX_INVALID", "REPLACEMENT_CHAR"}
MAX_FRAG, MAX_SRC = 6000, 9000
IMAGES_ALL = False      # v2_recover sets True: page image attached to every task
IMAGE_LATER = False     # prepare2 always attaches a crop/page image
PAGE_MIN_LAYER_Q = 0.0  # v2_recover sets 0.6: page-level tasks need a reliable text layer
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["fragment_id", "status", "corrected_text"],
          "properties": {"fragment_id": {"type": "string"}, "status": {"type": "string",
                         "enum": ["corrected", "unchanged", "insufficient_source"]}, "corrected_text": {"type": "string"}}}
SYSTEM = (
    "You repair one fragment of an Uzbek educational text produced by an OCR-correction model. You receive the "
    "fragment and trustworthy source evidence from the original PDF page (its embedded text layer and, when given, "
    "the page image). Return the fragment with ONLY source-verified problems corrected.\n"
    "Rules: preserve the author's wording, meaning, order and paragraph breaks; keep the original script (Uzbek Latin "
    "or Cyrillic) exactly as in the source; restore words, sentences or values that the source shows but the fragment "
    "lost; delete words that the source does not contain; fix symbols, numbers, units and formulas to match the "
    "source, writing formulas as valid LaTeX inside $...$ or $$...$$; keep names, dates and numbers exactly as in "
    "the source. Never paraphrase, summarise, translate, explain, expand, solve exercises or add content the source "
    "does not show. Do not include page numbers or running headers. If the source does not allow a reliable "
    "correction, return status insufficient_source and the fragment unchanged. Output JSON only.")


def log(msg):
    print(f"[v2-model {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_words(t):
    t = re.sub(r"\$[^$]*\$|\\[A-Za-z]+", " ", t)
    return [w.casefold().replace("ʻ", "").replace("ʼ", "").replace("'", "").replace("‘", "").replace("’", "")
            for w in re.findall(r"[^\W\d_]{3,}(?:[ʻʼ'‘’][^\W\d_]+)*", t)]


def nums(t):
    return Counter(re.findall(r"\d+(?:[.,]\d+)?", t))


def cyr_share(t):
    c = len(re.findall(r"[\u0400-\u04ff]", t))
    l = len(re.findall(r"[A-Za-z]", t))
    return c / max(1, c + l)


# ----------------------------------------------------------------------------- sources
_v1_off = None


def v1_text(i):
    global _v1_off
    if _v1_off is None:
        _v1_off = json.loads((C.W / "dashboard" / "v1_offsets.json").read_text()) if (C.W / "dashboard" / "v1_offsets.json").exists() else None
        if _v1_off is None:
            offs, pos = [], 0
            with open(C.V1 / C.V1_MAIN, "rb") as f:
                for line in f:
                    offs.append(pos)
                    pos += len(line)
            (C.W / "dashboard" / "v1_offsets.json").write_text(json.dumps(offs))
            _v1_off = offs
    with open(C.V1 / C.V1_MAIN, "rb") as f:
        f.seek(_v1_off[i])
        return json.loads(f.readline())["text"]


def row_text(c, i):
    fn, off, ln = c.execute("SELECT stage_file, stage_off, stage_len FROM rows WHERE row_index=?", (i,)).fetchone()
    if fn:
        with open(C.STAGE / fn, "rb") as f:
            f.seek(off)
            rec = json.loads(f.read(ln))
        if rec.get("v2_text") is not None:
            return rec["v2_text"]
    return v1_text(i)


def layer_quality(t):
    w = norm_words(t)
    if len(w) < 15:
        return 0.0
    from uzbek_corpus.pipeline import quality_recovery as qr
    return sum(1 for x in w if qr.known(x)) / len(w)


def locate_page_fragment(text, layers, page):
    """Contiguous paragraphs whose best-matching page (among page-1..page+1) is `page`."""
    paras = text.split("\n\n")
    sets = {p: set(norm_words(t)) for p, t in layers.items()}
    best = []
    for k, para in enumerate(paras):
        w = set(norm_words(para))
        if len(w) < 3:
            best.append((None, 0))
            continue
        sc = {p: len(w & s) / len(w) for p, s in sets.items()}
        bp = max(sc, key=sc.get)
        best.append((bp, sc[bp]))
    idx = [k for k, (bp, s) in enumerate(best) if bp == page and s >= 0.3]
    if not idx:
        return None
    a, b = idx[0], idx[-1]
    if b - a + 1 > 2 * len(idx) + 2:
        return None  # not contiguous: ambiguous location
    return a, b, "\n\n".join(paras[a:b + 1])


def locate_para(text, para_idx_v1, code, layers):
    paras = text.split("\n\n")
    # paragraph indices refer to V1 paragraphs; find the kept paragraph carrying the finding by content signal
    sig = {"PRIVATE_USE_AREA": R.PUA, "REPLACEMENT_CHAR": re.compile("\ufffd"), "MOJIBAKE": R.MOJIBAKE,
           "LEGACY_FONT_RESIDUE": re.compile(r"[іґІµЈ¤Ґ]")}.get(code)
    cands = [k for k, p in enumerate(paras) if (sig.search(p) if sig else ("$" in p or "\\" in p))]
    if code == "LATEX_INVALID":
        cands = [k for k in cands if R.latex_errors(paras[k], R.para_type(paras[k]))]
    if not cands:
        return None
    k = min(cands, key=lambda x: abs(x - (para_idx_v1 or 0)))
    w = set(norm_words(paras[k]))
    page = max(layers, key=lambda p: len(w & set(norm_words(layers[p]))) / max(1, len(w))) if layers else None
    return k, k, paras[k], page


# ----------------------------------------------------------------------------- queue
def build_queue(c):
    """All MAJOR fragments become tasks (deduplicated by document page / paragraph); located lazily."""
    n = Counter()
    for fid, ri, para, page, code, doc, pdf in c.execute(
            "SELECT f.frag_id, f.row_index, f.para, f.page, f.code, r.doc_sha, r.pdf FROM fragments f JOIN rows r USING(row_index) "
            "WHERE f.severity='major' AND f.state='pending' AND r.state='model_pending'").fetchall():
        kind = "page" if code in PAGE_CODES else ("para" if code in PARA_CODES else None)
        if not kind:
            n["not_model_eligible:" + code] += 1
            continue
        key = f"{doc}:{page}" if kind == "page" else f"{ri}:{para}:{code}"
        tid = C.sha(f"{key}:{code if kind == 'para' else 'page'}")[:20]
        ex = c.execute("SELECT frag_ids FROM model_tasks WHERE task_id=?", (tid,)).fetchone()
        if ex:
            ids = json.loads(ex[0])
            if fid not in ids:
                c.execute("UPDATE model_tasks SET frag_ids=? WHERE task_id=?", (json.dumps(ids + [fid]), tid))
            continue
        c.execute("INSERT INTO model_tasks(task_id, row_index, frag_ids, kind, doc_sha, pdf, page, para, state, created, updated, detail)"
                  " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (tid, ri, json.dumps([fid]), kind + ":" + code, doc, pdf, page, para,
                                                        "queued", time.time(), time.time(), json.dumps({"codes": [code]})))
        n[kind + ":" + code] += 1
    c.commit()
    q = dict(c.execute("SELECT kind, COUNT(*) FROM model_tasks GROUP BY kind"))
    tok = c.execute("SELECT COUNT(DISTINCT row_index) FROM model_tasks").fetchone()[0]
    info = {"tasks_by_kind": q, "tasks_total": sum(q.values()), "rows_with_tasks": tok, "added_this_run": dict(n)}
    c.execute("INSERT OR REPLACE INTO meta VALUES ('queue', ?)", (json.dumps(info),))
    c.commit()
    log(f"queue {info}")
    return info


_DOCS = {}


def open_doc(pdf):
    import fitz
    d = _DOCS.pop(pdf, None) or fitz.open(pdf)
    _DOCS[pdf] = d
    while len(_DOCS) > 6:
        _DOCS.pop(next(iter(_DOCS))).close()
    return d


def prepare(c, task):
    """Locate the fragment and gather source evidence; returns a request spec or (None, reason)."""
    import fitz
    tid, ri, kind, pdf, page, para = task
    code = kind.split(":", 1)[1]
    text = row_text(c, ri)
    try:
        doc = open_doc(pdf)
    except Exception:
        return None, "pdf_unreadable"
    if True:
        pages = range(max(1, (page or 1) - 1), min(len(doc), (page or 1) + 1) + 1) if page else None
        if kind.startswith("page"):
            layers = {p: doc[p - 1].get_text("text") for p in pages}
            loc = locate_page_fragment(text, layers, page)
            if not loc:
                return None, "fragment_not_located"
            a, b, frag = loc
            src_page = page
        else:
            ps, pe = c.execute("SELECT page_start, page_end FROM rows WHERE row_index=?", (ri,)).fetchone()
            rng = range(ps, min(pe, ps + 60) + 1)
            layers = {p: doc[p - 1].get_text("text") for p in rng if p <= len(doc)}
            loc = locate_para(text, para, code, layers)
            if not loc:
                return None, "fragment_not_located"
            a, b, frag, src_page = loc
        src = doc[src_page - 1].get_text("text") if src_page else ""
        img = None
        if IMAGES_ALL or code in VISUAL or (kind.startswith("page") and R.PUA.search(frag)):
            img = base64.b64encode(doc[src_page - 1].get_pixmap(dpi=130).tobytes("jpeg")).decode()
    if len(frag) > MAX_FRAG:
        return None, "fragment_too_large"
    q = layer_quality(src)
    if kind.startswith("page") and q < PAGE_MIN_LAYER_Q:
        return None, "source_text_layer_not_reliable"
    if not img and q < 0.35 and not IMAGE_LATER:
        return None, "source_text_layer_untrustworthy"
    return {"task_id": tid, "row_index": ri, "code": code, "kind": kind, "fragment": frag, "para_span": [a, b],
            "source": src[:MAX_SRC], "source_page": src_page, "image": img, "layer_quality": round(q, 3)}, None


def request(spec, attempt):
    from uzbek_corpus.config import load_api_config
    from uzbek_corpus.model_guard import ALLOWED_MODEL, validate_outgoing_payload
    from uzbek_corpus.qwen_client import get_session
    fid = spec["task_id"]
    user = (f"Problem detected: {spec['code']} (page {spec['source_page']}).\nfragment_id: {fid}\n\n"
            f"SOURCE TEXT LAYER OF THE PDF PAGE (may contain line breaks, hyphenation and running headers):\n<<<\n"
            f"{spec['source']}\n>>>\n\nFRAGMENT TO REPAIR (original model output):\n<<<\n{spec['fragment']}\n>>>")
    content = [{"type": "text", "text": user}]
    if spec["image"]:
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + spec["image"]}})
    est = int(len(spec["fragment"]) / 2.2) + 400
    payload = {"model": ALLOWED_MODEL, "temperature": 0, "max_tokens": min(6144, int(est * 1.6)),
               "chat_template_kwargs": {"enable_thinking": False},
               "response_format": {"type": "json_schema", "json_schema": {"name": "fragment_repair", "strict": True, "schema": SCHEMA}},
               "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content if spec["image"] else user}]}
    validate_outgoing_payload(payload, allowed_model_id=ALLOWED_MODEL)
    api = load_api_config()
    t = time.time()
    r = get_session(correction=bool(spec.get("_corr_slot"))).post(api["chat_url"], json=payload, timeout=(15, 300), allow_redirects=False)
    lat = time.time() - t
    if r.status_code != 200:
        return {"http": r.status_code, "error": r.text[:300], "latency": lat}
    d = r.json()
    u = d.get("usage") or {}
    ch = (d.get("choices") or [{}])[0]
    return {"http": 200, "latency": lat, "content": (ch.get("message") or {}).get("content") or "",
            "finish": ch.get("finish_reason"), "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"),
            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "served_model": d.get("model")}


CAMEL = re.compile(r"[a-zа-яёўқғҳ][A-ZА-ЯЁЎҚҒҲ][a-zа-яёўқғҳ]")
GLYPH_ARTIFACT = re.compile(r"[‗˝¨˚´`˙ˆ˜]")
APOS_DASH = str.maketrans({c: "'" for c in "ʻʼ‘’`´‛′‟"} | {c: "-" for c in "–—‐‑−‒―⁃"} | {c: '"' for c in "“”„«»"})


def _cosmetic(t):
    return re.sub(r"\s+", " ", t.translate(APOS_DASH)).strip()


def _tok(t):
    return [(m.group(1), m.group(2)) for m in re.finditer(r"(\S+)(\s*)", t)]


def merge(old, new, src, kind, lex_ok=False):
    """Keep only substantive, source-supported edits of the model output; returns (text, stats)."""
    from uzbek_corpus.pipeline import quality_recovery as qr
    import difflib
    ow, nw = _tok(old), _tok(new)
    sw = set(norm_words(src))
    stats = Counter()
    lead = old[:len(old) - len(old.lstrip())]
    out = []

    def words_of(seg):
        return norm_words(" ".join(w for w, _ in seg))

    def supported(seg):
        ws = words_of(seg)
        return all(w in sw or (lex_ok and qr.known(w) >= 1) for w in ws) and not GLYPH_ARTIFACT.search(" ".join(w for w, _ in seg))

    def mathy(seg):
        t = " ".join(w for w, _ in seg)
        return "$" in t or "\\" in t or bool(R.PUA.search(t)) or "\ufffd" in t

    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, [w for w, _ in ow], [w for w, _ in nw], autojunk=False).get_opcodes():
        a, b = ow[i1:i2], nw[j1:j2]
        if op == "equal":
            out += a
            continue
        ta, tb = " ".join(w for w, _ in a), " ".join(w for w, _ in b)
        if CAMEL.search(tb) and not CAMEL.search(ta) and "$" not in tb and "\\" not in tb:
            stats["mixed_case_artifact_reverted"] += 1
            out += a
            continue
        if kind.startswith("para") and (R.PUA.search(ta) or "\ufffd" in ta or (op != "insert" and mathy(a))):
            if "$" not in tb and "\\" not in tb:
                oldw = set(words_of(a))
                bad = [w for w in words_of(b) if w not in oldw and len(w) >= 3 and re.search(r"[a-zа-яёўқғҳ]", w)
                       and w not in sw and qr.known(w) < 1]
                if bad:
                    stats["symbol_edit_unsupported_word_reverted"] += 1
                    out += a
                    continue
            stats["math_or_symbol_edit"] += 1
            out += b
            continue
        if op == "replace" and _cosmetic(ta) == _cosmetic(tb):
            stats["cosmetic_reverted"] += 1
            out += a
            continue
        skel = lambda t: re.sub(r"[\W_ʻʼ]", "", t.translate(APOS_DASH)).casefold()
        if op in ("replace", "insert", "delete") and skel(ta) == skel(tb):
            stats["punctuation_or_spacing_only_reverted"] += 1
            out += a
            continue
        visual = kind.startswith("para") and (mathy(a) or mathy(b))
        if not kind.startswith("para") and (mathy(a) or re.search(r"[_^{}\\]", ta)):
            stats["page_task_math_edit_reverted"] += 1
            out += a
            continue
        from rapidfuzz import fuzz as _fz
        if op == "replace" and len(b) > len(a) > 1 and _fz.ratio(skel(ta), skel(tb)) >= 85:
            stats["model_word_split_reverted"] += 1
            out += a
            continue
        if (re.search(r"(?<=[^\W\d_])[,.;](?=[^\W\d_])", tb) and not re.search(r"(?<=[^\W\d_])[,.;](?=[^\W\d_])", ta)) \
                or ("<<" in tb and "<<" not in ta) or (ta.count("|") > tb.count("|")):
            stats["artifact_or_table_loss_reverted"] += 1
            out += a
            continue
        if op == "replace" and len(a) == 1 and len(b) > 1:
            joined = "".join(w for w, _ in b)
            from rapidfuzz import fuzz
            if fuzz.ratio(re.sub(r"[\W_]", "", joined), re.sub(r"[\W_]", "", ta)) >= 75:
                b = [(re.sub(r"(?<=\w)-(?=\w)", "", joined) if "-" not in ta else joined, a[0][1])]
                tb = b[0][0]
                stats["model_word_split_rejoined"] += 1
        if visual:
            stats["math_or_symbol_edit"] += 1
            out += b
            continue
        if op == "insert":
            if words_of(b) and supported(b):
                stats["insert_supported"] += 1
                out += b
            else:
                stats["insert_unsupported_dropped"] += 1
            continue
        if op == "delete":
            if not words_of(a) or any(w in sw for w in words_of(a)):
                stats["delete_of_source_words_reverted"] += 1
                out += a
            else:
                stats["delete_unsupported"] += 1
            continue
        # replace
        known_lost = [w for w in words_of(a) if qr.known(w) >= 3 and w not in sw and False]
        old_ok = [w for w in words_of(a) if w in sw]
        if supported(b) and (not old_ok or GLYPH_ARTIFACT.search(ta) or R.PUA.search(ta) or len(words_of(b)) >= len(old_ok)):
            from rapidfuzz import fuzz
            regress = [w for w in words_of(a) if qr.known(w) >= 3 and w not in words_of(b) and (w in sw or any(
                qr.known(x) == 0 and fuzz.ratio(w, x) >= 70 for x in words_of(b)))]
            if regress:
                stats["replace_would_drop_known_source_words"] += 1
                out += a
            else:
                stats["replace_supported"] += 1
                out += b
        else:
            stats["replace_unsupported_reverted"] += 1
            out += a
    text = lead + "".join(w + ws for w, ws in out).rstrip()
    return text, stats


def validate(spec, out):
    """Independent source-grounded validation. Returns (ok, reasons, corrected)."""
    try:
        j = json.loads(out)
    except ValueError:
        return False, ["invalid_json"], None
    if j.get("fragment_id") != spec["task_id"]:
        return False, ["fragment_id_mismatch"], None
    if j["status"] != "corrected":
        return False, [f"model_status:{j['status']}"], None
    old, src = spec["fragment"], spec["source"]
    raw_new, _ = R.fix_json_escaped_latex(j["corrected_text"].strip(), "formula")
    new, mstats = merge(old, raw_new, src, spec["kind"], lex_ok=not spec.get("source_reliable", True))
    from uzbek_corpus.validators import text_normalizer as tn
    new = tn.normalize_uzbek_apostrophes(new)
    spec["_merge_stats"] = dict(mstats)
    reasons = []
    if GLYPH_ARTIFACT.search(new) and not GLYPH_ARTIFACT.search(old):
        reasons.append("glyph_artifact_introduced")
    if not new:
        return False, ["empty"], None
    if new == old:
        return False, ["no_substantive_change"], None
    if re.search(r"</?think>|\b(?:I think|Let me|reasoning|As an AI)\b", new) or R.LEAK.search(new):
        reasons.append("reasoning_or_metadata_trace")
    if R.detect_loop(new):
        reasons.append("repetition_loop")
    if abs(cyr_share(new) - (cyr_share(src) if spec["code"] == "SCRIPT_CHANGED" else cyr_share(old))) > 0.15:
        reasons.append("script_changed")
    sw = set(norm_words(src))
    ow, nw = norm_words(old), norm_words(new)
    rec_old = sum(1 for w in set(ow) if w in sw) / max(1, len(sw))
    rec_new = sum(1 for w in set(nw) if w in sw) / max(1, len(sw))
    if spec["kind"].startswith("page"):
        if rec_new + 0.005 < rec_old:
            reasons.append(f"source_recall_dropped:{rec_old:.3f}->{rec_new:.3f}")
        if spec["code"] == "CONTENT_OMISSION" and rec_new < rec_old + 0.01:
            reasons.append("omission_not_restored")
        ratio = len(new) / max(1, len(old))
        if ratio > 2.5 or ratio < 0.5:
            reasons.append(f"length_ratio:{ratio:.2f}")
    from rapidfuzz import fuzz, process
    pool = list(sw | set(ow))
    added = [w for w in set(nw) - sw - set(ow) if not process.extractOne(w, pool, scorer=fuzz.ratio, score_cutoff=80)]
    if len(added) > max(2, 0.02 * len(set(nw))):
        reasons.append(f"unsupported_words:{','.join(sorted(added)[:6])}")
    ns, no, nn = nums(src), nums(old), nums(new)
    extra = [x for x in nn if x not in ns and x not in no]
    lost = [x for x in no if x in ns and x not in nn]
    if extra:
        reasons.append(f"unsupported_numbers:{','.join(extra[:5])}")
    if lost:
        reasons.append(f"source_numbers_lost:{','.join(lost[:5])}")
    if "$" in new or "\\" in new:
        ea = R.latex_errors(new, "formula" if new.lstrip().startswith("$$") else "paragraph")
        eb = R.latex_errors(old, "formula" if old.lstrip().startswith("$$") else "paragraph") if ("$" in old or "\\" in old) else []
        # no new LaTeX error type and never more errors; a LATEX_INVALID task must remove at least one error
        if ea and (not set(ea) <= set(eb) or len(ea) > len(eb) or (spec["code"] == "LATEX_INVALID" and len(ea) >= len(eb))):
            reasons.append("latex_invalid")
    if spec["code"] in ("PRIVATE_USE_AREA",) and R.PUA.search(new):
        reasons.append("pua_remains")
    if spec["code"] == "REPLACEMENT_CHAR" and "\ufffd" in new:
        reasons.append("replacement_char_remains")
    if spec["kind"].startswith("para"):
        strip = lambda t: [w for w in norm_words(re.sub(r"\$\$[\s\S]*?\$\$|\$[^$]*\$", " ", t))]
        a, b = strip(R.PUA.sub("", old)), strip(new)
        if a and abs(len(a) - len(b)) > max(2, 0.1 * len(a)):
            reasons.append("prose_outside_math_changed")
    return not reasons, reasons, new


def run_task(spec, c_lock, ck):
    res = {"spec": {k: v for k, v in spec.items() if k != "image"}, "attempts": []}
    for attempt in (1, 2):
        out = request(spec, attempt)
        res["attempts"].append({k: v for k, v in out.items() if k != "content"} | {"content": (out.get("content") or "")[:12000]})
        if out.get("http") != 200:
            if out.get("http") in (429, 500, 502, 503, 504) and attempt == 1:
                time.sleep(5)
                continue
            res["verdict"], res["reasons"] = "failed", [f"http_{out.get('http')}"]
            return res
        ok, reasons, new = validate(spec, out["content"])
        res["reasons"] = reasons
        if ok:
            res["verdict"], res["corrected"] = "accepted", new
            return res
        if any(r.startswith("model_status:insufficient") or r == "model_status:unchanged" for r in reasons):
            res["verdict"] = "rejected"
            return res  # no retry when the source is insufficient
    res["verdict"] = "rejected"
    return res


def pilot(n, conc, seed=11):
    c = C.connect()
    if not c.execute("SELECT 1 FROM model_tasks LIMIT 1").fetchone():
        build_queue(c)
    want = {"page:CONTENT_OMISSION": 30, "page:UNSUPPORTED_ADDITION": 20, "page:NUMBER_MISMATCH": 10,
            "page:SCRIPT_CHANGED": 5, "para:PRIVATE_USE_AREA": 15, "para:LATEX_INVALID": 15, "para:REPLACEMENT_CHAR": 3,
            "para:LEGACY_FONT_RESIDUE": 1, "para:MOJIBAKE": 1}
    scale = n / sum(want.values())
    rnd = random.Random(seed)
    chosen, rows_used, skipped = [], set(), Counter()
    for kind, k in want.items():
        k = max(1, round(k * scale))
        cands = c.execute("SELECT task_id, row_index, kind, pdf, page, para FROM model_tasks WHERE kind=? AND state='queued'",
                          (kind,)).fetchall()
        rnd.shuffle(cands)
        got = 0
        for t in cands:
            if got >= k or len(chosen) >= n:
                break
            if t[1] in rows_used:
                continue
            spec, why = prepare(c, t)
            if not spec:
                skipped[f"{kind}:{why}"] += 1
                c.execute("UPDATE model_tasks SET detail=json_set(COALESCE(detail,'{}'),'$.preflight',?), updated=? WHERE task_id=?",
                          (why, time.time(), t[0]))
                if skipped[f"{kind}:{why}"] > 40:
                    break
                continue
            chosen.append(spec)
            rows_used.add(t[1])
            got += 1
    c.commit()
    log(f"pilot: {len(chosen)} tasks prepared; preflight skips {dict(skipped)}")
    for s in chosen:
        c.execute("UPDATE model_tasks SET state='model_running', pilot=1, updated=? WHERE task_id=?", (time.time(), s["task_id"]))
    c.commit()
    lock = threading.Lock()
    out_f = open(C.W / "model_outputs" / "pilot_responses.jsonl", "a", encoding="utf-8")
    t0 = time.time()
    with ThreadPoolExecutor(conc) as ex:
        futs = {ex.submit(run_task, s, lock, None): s for s in chosen}
        for k, fut in enumerate(as_completed(futs), 1):
            s = futs[fut]
            try:
                res = fut.result()
            except Exception as err:
                res = {"verdict": "failed", "reasons": [f"{type(err).__name__}: {err}"], "attempts": []}
            att = res.get("attempts") or [{}]
            pt = sum(a.get("prompt_tokens") or 0 for a in att)
            ct = sum(a.get("completion_tokens") or 0 for a in att)
            rt = sum(a.get("reasoning_tokens") or 0 for a in att)
            lat = sum(a.get("latency") or 0 for a in att)
            detail = {"codes": [s["code"]], "fragment": s["fragment"], "corrected": res.get("corrected"),
                      "para_span": s["para_span"], "source_page": s["source_page"], "image_used": bool(s["image"]),
                      "layer_quality": s["layer_quality"], "reasons": res.get("reasons"), "attempts": len(att)}
            state = {"accepted": "accepted", "rejected": "rejected"}.get(res["verdict"], "failed")
            with lock:
                c.execute("UPDATE model_tasks SET state=?, attempts=?, prompt_tokens=?, completion_tokens=?, reasoning_tokens=?,"
                          " latency=?, thinking=?, verdict=?, detail=?, input_sha=?, updated=? WHERE task_id=?",
                          (state, len(att), pt, ct, rt, lat, "not_supported_by_backend (enable_thinking=false)",
                           res["verdict"], json.dumps(detail, ensure_ascii=False), C.sha(s["fragment"] + s["source"]),
                           time.time(), s["task_id"]))
                c.commit()
                out_f.write(json.dumps({"task_id": s["task_id"], **res}, ensure_ascii=False) + "\n")
                out_f.flush()
            if k % 10 == 0:
                log(f"pilot {k}/{len(chosen)} done")
    out_f.close()
    summarize(c, time.time() - t0, conc)


def summarize(c, wall, conc):
    rows = c.execute("SELECT kind, verdict, prompt_tokens, completion_tokens, reasoning_tokens, latency, detail, attempts FROM model_tasks "
                     "WHERE pilot=1 AND verdict IS NOT NULL").fetchall()
    by = {}
    reasons = Counter()
    for kind, v, pt, ct, rt, lat, det, att in rows:
        b = by.setdefault(kind, Counter())
        b[v] += 1
        b["prompt_tokens"] += pt or 0
        b["completion_tokens"] += ct or 0
        for r in json.loads(det).get("reasons") or []:
            reasons[r.split(":")[0]] += 1
    tot = Counter()
    for b in by.values():
        tot.update(b)
    n = len(rows)
    lats = sorted(r[5] or 0 for r in rows)
    queue = dict(c.execute("SELECT kind, COUNT(*) FROM model_tasks WHERE state='queued' GROUP BY kind"))
    per_task = (tot["prompt_tokens"] + tot["completion_tokens"]) / max(1, n)
    info = {"tasks": n, "accepted": tot["accepted"], "rejected": tot["rejected"], "failed": tot["failed"],
            "acceptance_rate": round(tot["accepted"] / max(1, n), 3), "prompt_tokens": tot["prompt_tokens"],
            "completion_tokens": tot["completion_tokens"], "reasoning_tokens": 0,
            "latency_p50": round(lats[n // 2], 2) if n else None, "latency_p95": round(lats[int(n * 0.95) - 1], 2) if n else None,
            "wall_seconds": round(wall, 1), "concurrency": conc, "by_kind": {k: dict(v) for k, v in by.items()},
            "rejection_reasons": dict(reasons.most_common()), "remaining_queue": queue,
            "avg_tokens_per_task": round(per_task), "projected_tokens_full_queue": round(per_task * sum(queue.values())),
            "thinking": "not supported by backend (verified); not simulated"}
    c.execute("INSERT OR REPLACE INTO meta VALUES ('pilot', ?)", (json.dumps(info),))
    c.commit()
    (C.W / "reports" / "pilot_report.json").write_text(json.dumps(info, indent=1))
    log(f"PILOT SUMMARY {json.dumps(info)}")


def rescore():
    """Offline re-validation of stored pilot responses with the current validator (no model requests)."""
    c = C.connect()
    n = Counter()
    for line in open(C.W / "model_outputs" / "pilot_responses.jsonl", encoding="utf-8"):
        r = json.loads(line)
        row = c.execute("SELECT detail, verdict FROM model_tasks WHERE task_id=?", (r["task_id"],)).fetchone()
        if not row or not r.get("spec"):
            continue
        det = json.loads(row[0])
        sp = r["spec"]
        sp["fragment"] = det["fragment"]
        content = (r.get("attempts") or [{}])[-1].get("content", "")
        ok, reasons, new = validate(sp, content) if content else (False, ["no_response"], None)
        det.setdefault("validator_history", []).append({"verdict": row[1], "reasons": det.get("reasons")})
        det.update(corrected=new if ok else None, reasons=reasons, merge_stats=sp.get("_merge_stats"),
                   validator="V2-VAL-v2 (minimal source-supported patch)")
        v = "accepted" if ok else "rejected"
        c.execute("UPDATE model_tasks SET state=?, verdict=?, detail=?, updated=? WHERE task_id=?",
                  (v, v, json.dumps(det, ensure_ascii=False), time.time(), r["task_id"]))
        n[v] += 1
    c.commit()
    log(f"rescored {dict(n)}")
    wall = json.loads((c.execute("SELECT value FROM meta WHERE key='pilot'").fetchone() or ['{"wall_seconds": 84.0}'])[0]).get("wall_seconds", 84.0)
    summarize(c, wall, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--build-queue", action="store_true")
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args()
    if a.rescore:
        rescore()
    if a.build_queue:
        build_queue(C.connect())
    if a.pilot:
        pilot(min(a.pilot, 100), min(a.concurrency, 4))


if __name__ == "__main__":
    main()


# ============================================================================ V2-PROMPTS-v2 (specialized prompts)
import v2_prompts as P  # noqa: E402

HIGH_VALUE = {"math", "chemistry", "sci_numbers", "table", "legacy_unicode", "missing_passage"}
DPI_FINE = {"math", "chemistry", "sci_numbers", "table", "legacy_unicode"}


def _crop(page, frag, cat, q):
    """Render the fragment region (from text-layer word boxes) at higher resolution; full page when not locatable."""
    import fitz
    fw = {w for w in norm_words(frag) if len(w) >= 3}
    ys = []
    if q >= 0.35 and fw:
        for x0, y0, x1, y1, w, *_ in page.get_text("words"):
            nw = norm_words(w)
            if nw and nw[0] in fw:
                ys.append(y0)
    rect = page.rect
    ys.sort()
    if len(ys) >= 3:
        H = max(60.0, min(rect.height, (len(frag) / 70 + 2) * 16))
        best, lo = (0, ys[0]), 0
        for hi_i in range(len(ys)):            # densest vertical window of height H
            while ys[hi_i] - ys[lo] > H:
                lo += 1
            if hi_i - lo + 1 > best[0]:
                best = (hi_i - lo + 1, ys[lo])
        lo = best[1]
        hi = max(y for y in ys if lo <= y <= lo + H) + 14
        pad = 28
        clip = fitz.Rect(rect.x0, max(rect.y0, lo - pad), rect.x1, min(rect.y1, hi + pad))
        dpi = 200 if cat in DPI_FINE else 150
        how = "crop"
    else:
        clip, dpi, how = rect, 130, "full_page"
    dpi = min(dpi, int(1700 * 72 / max(1, clip.width)))
    pix = page.get_pixmap(dpi=dpi, clip=clip)
    return base64.b64encode(pix.tobytes("jpeg")).decode(), {"mode": how, "dpi": dpi, "px": [pix.width, pix.height]}


def _source_window(src, frag):
    lines = src.split("\n")
    fw = set(norm_words(frag))
    hit = [k for k, l in enumerate(lines) if norm_words(l) and sum(w in fw for w in norm_words(l)) / len(norm_words(l)) >= 0.3]
    if not hit:
        return src[:min(len(src), 3 * len(frag) + 300)]
    lo, hi = hit[int(len(hit) * 0.05)], hit[min(len(hit) - 1, int(len(hit) * 0.95))]
    win = "\n".join(lines[max(0, lo - 1):hi + 2])
    return win[:3 * len(frag) + 300]


def _v1_fragment(ri, frag, span):
    from rapidfuzz import fuzz
    paras = v1_text(ri).split("\n\n")
    n = max(1, span[1] - span[0] + 1)
    best, score = None, -1
    for k in range(max(0, span[0] - 60), min(len(paras), span[0] + 61)):
        cand = "\n\n".join(paras[k:k + n])
        sc = fuzz.ratio(cand[:3000], frag[:3000])
        if sc > score:
            best, score = cand, sc
    return best if score >= 50 else None


def _location(code, frag):
    if code in ("PRIVATE_USE_AREA", "REPLACEMENT_CHAR", "MOJIBAKE", "LEGACY_FONT_RESIDUE"):
        pat = {"PRIVATE_USE_AREA": R.PUA, "REPLACEMENT_CHAR": re.compile("\ufffd"), "MOJIBAKE": R.MOJIBAKE,
               "LEGACY_FONT_RESIDUE": re.compile(r"[іґІµЈ¤Ґ]")}[code]
        locs = [f"offset {m.start()}: …{frag[max(0, m.start() - 20):m.end() + 20]}…" for m in list(pat.finditer(frag))[:5]]
        return "; ".join(locs) or code
    if code == "LATEX_INVALID":
        return "LaTeX problems: " + ", ".join(R.latex_errors(frag, R.para_type(frag))[:5])
    return {"NUMBER_MISMATCH": "numbers printed on this page are missing or different in the fragment",
            "UNSUPPORTED_ADDITION": "the fragment contains text not found on this page",
            "CONTENT_OMISSION": "text printed on this page is missing from the fragment",
            "SCRIPT_CHANGED": "the fragment's script differs from the printed page"}.get(code, code)


def prepare2(c, task):
    """Structured, minimal evidence for one fragment (specialized prompt routing)."""
    spec, why = prepare(c, task)
    if not spec:
        return None, why
    code, frag = spec["code"], spec["fragment"]
    q = spec["layer_quality"]
    cat, script = P.route(spec["kind"], frag, cyr_share(spec["source"]) if code == "SCRIPT_CHANGED" else cyr_share(frag))
    doc = open_doc(task[3])
    page = doc[spec["source_page"] - 1]
    img, imeta = _crop(page, frag, cat, q)
    src = spec["source"]
    reliable = q >= 0.6
    texts = row_text(c, spec["row_index"]).split("\n\n")
    a, b = spec["para_span"]
    spec.update(image=img, image_meta=imeta, template=cat, script=script, source_reliable=q >= 0.35,
                source_label="reliable" if reliable else ("possibly corrupted - the image is the authority" if q >= 0.35 else None),
                source=_source_window(src, frag) if q >= 0.35 else "",
                v1_fragment=_v1_fragment(spec["row_index"], frag, spec["para_span"]),
                ctx_before=(texts[a - 1][-250:] if a > 0 else ""), ctx_after=(texts[b + 1][:250] if b + 1 < len(texts) else ""),
                location=_location(code, frag), prompt_version=P.PROMPT_VERSION)
    return spec, None


def _post(payload):
    from uzbek_corpus.config import load_api_config
    from uzbek_corpus.model_guard import ALLOWED_MODEL, validate_outgoing_payload
    from uzbek_corpus.qwen_client import get_session
    payload["model"] = ALLOWED_MODEL
    payload["chat_template_kwargs"] = {"enable_thinking": False}   # thinking verified unsupported; never simulated
    validate_outgoing_payload(payload, allowed_model_id=ALLOWED_MODEL)
    api = load_api_config()
    t = time.time()
    r = get_session(correction=bool(payload.pop("_corr", False))).post(api["chat_url"], json=payload, timeout=(15, 300),
                                                                         allow_redirects=False)
    lat = time.time() - t
    if r.status_code != 200:
        return {"http": r.status_code, "error": r.text[:300], "latency": lat}
    d = r.json()
    u = d.get("usage") or {}
    ch = (d.get("choices") or [{}])[0]
    return {"http": 200, "latency": lat, "content": (ch.get("message") or {}).get("content") or "", "finish": ch.get("finish_reason"),
            "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"), "served_model": d.get("model")}


def request2(spec):
    frag = spec["fragment"]
    parts = [f"TASK_ID: {spec['task_id']}", f"ERROR CATEGORY: {spec['code']} (template: {spec['template']})",
             f"PHYSICAL PAGE: {spec['source_page']}", f"DETECTED ERROR LOCATION: {spec['location']}"]
    if spec["source"]:
        parts.append(f"SOURCE TEXT LAYER ({spec['source_label']}):\n<<<\n{spec['source']}\n>>>")
    else:
        parts.append("SOURCE TEXT LAYER: not available or unreliable - use the page image only.")
    if spec["ctx_before"]:
        parts.append(f"CONTEXT BEFORE (do not edit): …{spec['ctx_before']}")
    if spec.get("v1_fragment") and spec["v1_fragment"] != frag:
        parts.append(f"V1 FRAGMENT (original model transcription):\n<<<\n{spec['v1_fragment'][:6000]}\n>>>")
    else:
        parts.append("V1 FRAGMENT: identical to the Python-repaired fragment.")
    parts.append(f"PYTHON-REPAIRED FRAGMENT (correct this one; between the markers):\n<<<\n{frag}\n>>>")
    if spec["ctx_after"]:
        parts.append(f"CONTEXT AFTER (do not edit): {spec['ctx_after']}…")
    user = "\n\n".join(parts)
    est = int(len(frag) / 2.2)
    payload = {"temperature": 0, "max_tokens": min(8192, 2 * est + 350),
               "response_format": {"type": "json_schema", "json_schema": {"name": "fragment_correction", "strict": True, "schema": P.SCHEMA}},
               "messages": [{"role": "system", "content": P.system_prompt(spec["template"], spec["script"])},
                            {"role": "user", "content": [{"type": "text", "text": user},
                                                         {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + spec["image"]}}]}],
               "_corr": spec.get("_corr_slot")}
    return _post(payload)


def _schema_ok(j):
    if not isinstance(j, dict) or set(j) != set(P.SCHEMA["required"]):
        return False
    return (isinstance(j["task_id"], str) and j["status"] in P.SCHEMA["properties"]["status"]["enum"]
            and isinstance(j["original_fragment"], str) and isinstance(j["corrected_fragment"], str)
            and isinstance(j["error_types"], list) and isinstance(j["source_evidence"], str)
            and isinstance(j["confidence"], (int, float)) and 0 <= j["confidence"] <= 1)


def validate2(spec, content):
    """Schema + identity checks, then the independent deterministic validator. Returns (verdict, reasons, corrected, model_json)."""
    try:
        j = json.loads(content)
    except ValueError:
        return "rejected", ["invalid_json"], None, None
    if not _schema_ok(j):
        return "rejected", ["schema_invalid"], None, None
    if j["task_id"] != spec["task_id"]:
        return "rejected", ["task_id_mismatch"], None, j
    for key in ("corrected_fragment", "original_fragment"):         # echoed prompt delimiters are not content
        j[key] = re.sub(r"^\s*<<<\s*\n?|\n?\s*>>>\s*$", "", j[key])
    # identity: the patch is bound to the stored fragment by task_id (export applies it only to that exact text);
    # the model's echo must still clearly be the same fragment (it may normalize apostrophes, escapes and delimiters)
    from rapidfuzz import fuzz
    canon = lambda t: re.sub(r"\s+|\\n|<<<|>>>|\$", "", t.translate(APOS_DASH)).replace("ʻ", "'").replace("ʼ", "'")
    sim = fuzz.ratio(canon(j["original_fragment"]), canon(spec["fragment"]))
    spec["_echo_similarity"] = round(sim, 1)
    if sim < 60:
        return "rejected", [f"fragment_identity_mismatch:{sim:.0f}"], None, j
    if j["status"] == "NO_CHANGE":
        return "no_change", ["model_status:NO_CHANGE"], None, j
    if j["status"] in ("UNRECOVERABLE", "NEEDS_MORE_EVIDENCE"):
        return "unverifiable", [f"model_status:{j['status']}"], None, j
    ok, reasons, new = validate(spec, json.dumps({"fragment_id": spec["task_id"], "status": "corrected",
                                                  "corrected_text": j["corrected_fragment"]}))
    return ("accepted" if ok else "rejected"), reasons, new, j


def needs_verifier(spec):
    ms = spec.get("_merge_stats") or {}
    return spec["template"] in HIGH_VALUE and (ms.get("math_or_symbol_edit", 0) > 0 or not spec.get("source_label") == "reliable")


def verify2(spec, corrected):
    user = (f"TASK_ID: {spec['task_id']}\nPHYSICAL PAGE: {spec['source_page']}\nERROR CATEGORY: {spec['code']}\n\n"
            f"ORIGINAL FRAGMENT:\n<<<\n{spec['fragment']}\n>>>\n\nPROPOSED CORRECTED FRAGMENT:\n<<<\n{corrected}\n>>>")
    payload = {"temperature": 0, "max_tokens": 400,
               "response_format": {"type": "json_schema", "json_schema": {"name": "verification", "strict": True, "schema": P.VERIFY_SCHEMA}},
               "messages": [{"role": "system", "content": P.VERIFY_SYSTEM},
                            {"role": "user", "content": [{"type": "text", "text": user},
                                                         {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + spec["image"]}}]}],
               "_corr": spec.get("_corr_slot")}
    return _post(payload)


def run_task2(spec):
    """<=1 extra attempt after a failed one; no retry for NO_CHANGE/UNRECOVERABLE; optional source-grounded verifier."""
    res = {"attempts": [], "template": spec["template"]}
    for attempt in (1, 2):
        out = request2(spec)
        res["attempts"].append({k: v for k, v in out.items() if k != "content"} | {"content": (out.get("content") or "")[:16000],
                                                                                  "role": "correction"})
        if out.get("http") != 200:
            if out.get("http") in (429, 500, 502, 503, 504) and attempt == 1:
                time.sleep(5)
                continue
            res.update(verdict="failed", reasons=[f"http_{out.get('http')}"])
            return res
        verdict, reasons, new, j = validate2(spec, out["content"])
        res.update(verdict=verdict, reasons=reasons, model_status=(j or {}).get("status"),
                   model_raw=(j or {}).get("corrected_fragment"), confidence=(j or {}).get("confidence"),
                   error_types=(j or {}).get("error_types"), evidence=(j or {}).get("source_evidence"))
        if verdict == "accepted":
            res["corrected"] = new
            break
        if verdict in ("no_change", "unverifiable"):
            return res
    if res.get("verdict") != "accepted":
        return res
    if needs_verifier(spec):
        out = verify2(spec, res["corrected"])
        res["attempts"].append({k: v for k, v in out.items() if k != "content"} | {"content": (out.get("content") or "")[:2000],
                                                                                  "role": "verifier"})
        try:
            vj = json.loads(out.get("content") or "")
            v = vj["verdict"]
        except (ValueError, KeyError, TypeError):
            v, vj = "UNVERIFIABLE", {}
        res["verifier"] = {"verdict": v, "categories": vj.get("error_categories"), "locations": vj.get("locations")}
        if v == "REJECT":
            res.update(verdict="rejected", reasons=["verifier_reject"], corrected=None)
        elif v != "ACCEPT":
            res.update(verdict="unverifiable", reasons=["verifier_unverifiable"], corrected=None)
    return res
