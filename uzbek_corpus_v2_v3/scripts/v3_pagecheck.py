#!/usr/bin/env python3
"""V3 page-level source re-check (CONTENT_OMISSION, NUMBER_MISMATCH, UNSUPPORTED_ADDITION, SCRIPT_CHANGED).

The V2 page tasks were raised by QR on the ORIGINAL OCR page outputs, before V2's deterministic repairs and
model patches. Here every unresolved page task is re-checked against the CURRENT V2 text:
  native PDF text layer of the page (+ neighbours)  <->  word-level alignment  <->  V2 row text
Outcomes per task: resolved_false_positive / confirmed (+ deterministic patch when strictly anchored) /
confirmed_unpatchable / source_unreliable / not_located / pdf_unreadable.
Deterministic patches (all require exact equal anchors on both sides in BOTH texts, reliable text layer):
  NUMBER    1:1 numeric token substitution or 1-2 numeric token insertion, source token copied verbatim
  OMISSION  insertion of a missing source run (prose-like, not a running header, not present elsewhere)
  ADDITION  removal of a V2 run absent from the source on pages WITHOUT images (all visible text is native)
  SCRIPT    whole-token restoration of source-script tokens when V2 is a pure transliteration of the source
Never rewrites anything that is not anchored. Read-only on PDFs, V2 and v2.sqlite."""
import argparse, difflib, json, os, re, sqlite3, sys, time, unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
W = HERE.parent
V2 = W / "final_dataset" / "v2" / "uzbek_corpus_active_phase_v2.jsonl"
PROV = W / "final_dataset" / "v2" / "section_provenance.jsonl"
DB = W / "checkpoints" / "v3.sqlite"
V2DB = W / "checkpoints" / "v2.sqlite"
VERSION = "V3-PAGECHECK-v1.0"
OFFS = W / "checkpoints" / "v3_v2_offsets.json"

TOK = re.compile(r"[^\W_]+(?:[ʻʼ'‘’`][^\W\d_]+)*|\d+(?:[.,]\d+)*")
NUM = re.compile(r"^\d+(?:[.,]\d+)*$")
APOS = str.maketrans("", "", "ʻʼ'‘’`")
CYR2LAT = {"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "j", "з": "z", "и": "i",
           "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
           "у": "u", "ф": "f", "х": "x", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "", "ь": "", "ы": "i",
           "э": "e", "ю": "yu", "я": "ya", "ў": "o", "қ": "q", "ғ": "g", "ҳ": "h"}


def norm(t):
    return unicodedata.normalize("NFC", t).casefold().translate(APOS)


def translit_key(t):
    t = norm(t)
    out = "".join(CYR2LAT.get(ch, ch) for ch in t)
    return re.sub(r"^ye", "e", out)


def toks(text):
    return [(m.group(), m.start(), m.end()) for m in TOK.finditer(text)]


_off = None


def v2_text(i):
    global _off
    if _off is None:
        _off = json.loads(OFFS.read_text())
    with open(V2, "rb") as f:
        f.seek(_off[i])
        return json.loads(f.readline())["text"]


_qr = None


def known(w):
    global _qr
    if _qr is None:
        from uzbek_corpus.pipeline import quality_recovery as qr
        _qr = qr
    return _qr.known(w)


def layer_q(words):
    w = [x for x in words if len(x) >= 3 and not x.isdigit()]
    if len(w) < 15:
        return 0.0
    return sum(1 for x in w if known(x)) / len(w)


def running_lines(doc, pno):
    """Normalized first/last two lines of neighbouring pages: running headers/footers."""
    out = set()
    for q in (pno - 2, pno - 1, pno + 1, pno + 2):
        if 1 <= q <= len(doc):
            lines = [l.strip() for l in doc[q - 1].get_text("text").split("\n") if l.strip()]
            for l in lines[:2] + lines[-2:]:
                out.add(re.sub(r"\d+", "#", norm(l)))
    return out


def window(v2t, src_n, page_words, keyf=None):
    """V2 token index window best matching the page: densest run of page words."""
    vn = [(keyf or norm)(t[0]) for t in v2t]
    if not vn:
        return None
    hit = [1 if w in page_words else 0 for w in vn]
    L = max(40, int(len(src_n) * 1.3))
    if len(vn) <= L:
        a, b = 0, len(vn)
    else:
        s = sum(hit[:L])
        best, bi = s, 0
        for i in range(L, len(vn)):
            s += hit[i] - hit[i - L]
            if s > best:
                best, bi = s, i - L + 1
        a, b = bi, bi + L
    pad = max(20, L // 4)
    a, b = max(0, a - pad), min(len(vn), b + pad)
    cover = sum(hit[a:b]) / max(1, b - a)
    return a, b, cover


def page_text_blocks(page):
    """Text in extraction order rebuilt from words, with (start, end, block, x0, x1) spans per word."""
    parts, spans, pos, prev = [], [], 0, None
    bbox = {}
    for x0, y0, x1, y1, w, b, l, n in page.get_text("words", sort=False):
        sep = "" if prev is None else (" " if prev == (b, l) else "\n")
        parts.append(sep + w)
        pos += len(sep)
        spans.append((pos, pos + len(w), b))
        pos += len(w)
        prev = (b, l)
        bx = bbox.setdefault(b, [x0, x1])
        bx[0], bx[1] = min(bx[0], x0), max(bx[1], x1)
    return "".join(parts), spans, bbox


def _block_of(spans, starts, off):
    import bisect
    k = bisect.bisect_right(starts, off) - 1
    return spans[k][2] if 0 <= k < len(spans) else None


def same_column(bbox, run_blocks, anchor_blocks):
    ax = [bbox[b] for b in anchor_blocks if b in bbox]
    if not ax:
        return False
    lo, hi = min(x[0] for x in ax), max(x[1] for x in ax)
    for b in run_blocks:
        x0, x1 = bbox.get(b, (0, 0))
        if x1 <= x0 or (min(x1, hi) - max(x0, lo)) / (x1 - x0) < 0.5:
            return False
    return len(set(run_blocks) | set(anchor_blocks)) <= 4


def alpha(ts):
    return all(len(t) >= 2 and not any(ch.isdigit() for ch in t) for t in ts)


def check_page(doc, pno, kinds, rows_text, neigh_text, has_images):
    page = doc[pno - 1]
    src, wspans, bbox = page_text_blocks(page)
    wstarts = [x[0] for x in wspans]
    st = toks(src)
    src_n = [norm(t[0]) for t in st]
    q = layer_q(src_n)
    res = {"layer_quality": round(q, 3), "src_tokens": len(st)}
    if len(st) < 15:
        return {k: ("source_unreliable", dict(res, why="empty_or_tiny_text_layer")) for k in kinds}, []
    if q < 0.6:
        return {k: ("source_unreliable", dict(res, why="text_layer_quality<0.6")) for k in kinds}, []
    text = rows_text
    v2t = toks(text)
    w = window(v2t, src_n, set(src_n))
    if (not w or w[2] < 0.35) and "SCRIPT_CHANGED" in kinds:      # transliterated V2 vs source script
        w2 = window(v2t, src_n, {translit_key(x) for x in src_n}, translit_key)
        if w2 and (not w or w2[2] > w[2]):
            w = w2
    if not w or w[2] < 0.35:
        return {k: ("not_located", dict(res, cover=round(w[2], 3) if w else 0)) for k in kinds}, []
    a, b, cover = w
    vt = v2t[a:b]
    vn = [norm(t[0]) for t in vt]
    sm = difflib.SequenceMatcher(None, vn, src_n, autojunk=False)
    ops = sm.get_opcodes()
    res.update(cover=round(cover, 3), match_ratio=round(sm.ratio(), 3))
    nb = [norm(t[0]) for t in toks(page.get_text("text") + " " + " ".join(
        doc[x - 1].get_text("text") for x in (pno - 1, pno + 1) if 1 <= x <= len(doc)))]
    nb_set = set(nb)
    elsewhere = norm(text[:vt[0][1]] + " " + text[vt[-1][2]:] + " " + neigh_text) if vt else ""
    run_lines = running_lines(doc, pno)
    out, patches = {}, []

    def anchored(k):
        before = ops[k - 1] if k > 0 else None
        after = ops[k + 1] if k + 1 < len(ops) else None
        lb = before[2] - before[1] if before and before[0] == "equal" else 0
        la = after[2] - after[1] if after and after[0] == "equal" else 0
        return lb, la

    omiss, add, nums = [], [], []
    for k, (op, i1, i2, j1, j2) in enumerate(ops):
        lb, la = anchored(k)
        if op in ("insert", "replace") and (j2 - j1) >= 6 and (i2 - i1) <= 1:
            omiss.append((k, i1, i2, j1, j2, lb, la))
        if op == "delete" and (i2 - i1) >= 3:
            add.append((k, i1, i2, lb, la))
        if op == "replace" and i2 - i1 == 1 and j2 - j1 == 1 and NUM.match(vt[i1][0]) and NUM.match(st[j1][0]):
            nums.append(("sub", k, i1, j1, lb, la))
        if op == "insert" and 1 <= j2 - j1 <= 2 and all(NUM.match(st[j][0]) for j in range(j1, j2)):
            nums.append(("ins", k, i1, j1, lb, la, j2))

    # ---------------------------------------------------------------- CONTENT_OMISSION
    if "CONTENT_OMISSION" in kinds:
        real, fixes, why = [], 0, Counter()
        for k, i1, i2, j1, j2, lb, la in omiss:
            run = src_n[j1:j2]
            rtxt = src[st[j1][1]:st[j2 - 1][2]]
            line_keys = {re.sub(r"\d+", "#", norm(l.strip())) for l in rtxt.split("\n") if l.strip()}
            if line_keys and line_keys <= run_lines:
                why["running_header"] += 1
                continue
            words = [x for x in run if not x.isdigit()]
            if len(words) < 5 or sum(1 for x in words if len(x) >= 3 and known(x)) / max(1, len(words)) < 0.6:
                why["not_prose_like"] += 1
                continue
            if " ".join(run[:6]) in " ".join(norm(t[0]) for t in toks(elsewhere)):
                why["present_elsewhere"] += 1
                continue
            near = set(vn[max(0, i1 - 60): i2 + 60])
            if sum(1 for x in set(run) if x in near) / max(1, len(set(run))) >= 0.5:
                why["reformatted_nearby"] += 1
                continue
            real.append((k, i1, j1, j2, lb, la))
        def candidate(i1, j1, j2, reason):
            if q < 0.75 or j2 - j1 > 300:
                return
            run = re.sub(r"\u00ad\s*", "", src[st[j1][1]:st[j2 - 1][2]])
            run = re.sub(r"\s+", " ", re.sub(r"(\w+) ?-\n(\w+)", lambda m: m.group(1) + m.group(2) if known(m.group(1) + m.group(2))
                                              else m.group(1) + "-" + m.group(2), run)).strip()
            if re.search(r"[\ue000-\uf8ff\ufffd]", run):
                return
            sc = False
            if j1 >= 1 and j2 < len(st):
                rb = {_block_of(wspans, wstarts, st[j][1]) for j in range(j1, j2)}
                ab = {_block_of(wspans, wstarts, st[j1 - 1][1]), _block_of(wspans, wstarts, st[j2][1])}
                sc = same_column(bbox, rb, ab)
            a0 = vt[max(0, min(i1, len(vt) - 1) - 45)][1]
            b0 = vt[min(len(vt) - 1, i1 + 45)][2]
            patches.append({"category": "MODEL_CANDIDATE:CONTENT_OMISSION", "reason": reason, "source_run": run,
                            "src_before": src[max(0, st[j1][1] - 160):st[j1][1]], "src_after": src[st[j2 - 1][2]:st[j2 - 1][2] + 160],
                            "v2_window": text[a0:b0], "v2_window_start": a0, "src_tokens": j2 - j1, "layer_quality": round(q, 3),
                            "same_column": bool(sc)})
        for k, i1, j1, j2, lb, la in real:
            if not (lb >= 4 and la >= 4 and q >= 0.75 and i1 < len(vt) and j1 >= 3 and j2 + 3 <= len(st)):
                why["weak_anchors"] += 1
                candidate(i1, j1, j2, "weak_anchors")
                continue
            if j2 - j1 > 80:
                why["run_too_long_for_deterministic"] += 1
                candidate(i1, j1, j2, "run_too_long_for_deterministic")
                continue
            if not (alpha(vn[max(0, i1 - 3):i1]) and alpha(vn[i1:i1 + 3]) and alpha(src_n[j1 - 3:j1]) and alpha(src_n[j2:j2 + 3])):
                why["non_word_anchors"] += 1
                candidate(i1, j1, j2, "non_word_anchors")
                continue
            rb = {_block_of(wspans, wstarts, st[j][1]) for j in range(j1, j2)}
            ab = {_block_of(wspans, wstarts, st[j1 - 1][1]), _block_of(wspans, wstarts, st[j2][1])}
            if not same_column(bbox, rb, ab):
                why["other_column_or_flow"] += 1
                continue
            if True:
                seg_end = st[j2][1] if j2 < len(st) else len(src)
                ins = src[st[j1][1]:seg_end]
                ins = re.sub(r"\u00ad\s*", "", ins)
                ins = re.sub(r"(\w+) ?-\n(\w+)", lambda m: m.group(1) + m.group(2) if known(m.group(1) + m.group(2))
                             else m.group(1) + "-" + m.group(2), ins)
                ins = re.sub(r"\s+", " ", ins).strip()
                if re.search(r"[\ue000-\uf8ff\ufffd]", ins):
                    why["run_has_pua"] += 1
                    continue
                pos = vt[i1][1]
                sep = " "
                mh = re.search(r"(\w+) ?-$", ins)
                nw = re.match(r"[a-zа-яўқғҳ]\w*", text[pos:pos + 40])
                if mh and nw and (ins.endswith(mh.group(1) + "-") or known(mh.group(1) + nw.group())):
                    ins, sep = ins[:mh.start()] + mh.group(1), ""   # word split across the gap (parcha-|lana)
                patches.append({"category": "CONTENT_OMISSION", "pos": pos, "old": "", "new": ins + sep,
                                "before": text[max(0, pos - 60):pos], "after": text[pos:pos + 60],
                                "anchor_tokens": [lb, la], "src_tokens": j2 - j1})
                fixes += 1
        if not real:
            out["CONTENT_OMISSION"] = ("resolved_false_positive", dict(res, why=dict(why)))
        elif fixes == len(real):
            out["CONTENT_OMISSION"] = ("confirmed_patched", dict(res, runs=len(real), why=dict(why)))
        else:
            out["CONTENT_OMISSION"] = ("confirmed_unpatchable", dict(res, runs=len(real), patched=fixes, why=dict(why)))

    # ---------------------------------------------------------------- UNSUPPORTED_ADDITION
    if "UNSUPPORTED_ADDITION" in kinds:
        real, fixes, why = [], 0, Counter()
        nb_tr = {translit_key(x) for x in nb_set}
        for k, i1, i2, lb, la in add:
            run = vn[i1:i2]
            if sum(1 for x in run if x in nb_set or translit_key(x) in nb_tr) / len(run) >= 0.2:
                why["supported_by_neighbour_pages"] += 1
                continue
            if all(x.isdigit() for x in run):
                why["numbers_only"] += 1
                continue
            real.append((i1, i2, lb, la))
        for i1, i2, lb, la in real:
            span = text[vt[i1][1]:vt[i2 - 1][2]]
            if has_images:
                why["page_has_images"] += 1
                continue
            s0_, e0_ = vt[i1][1], vt[i2 - 1][2]
            ctx = text[max(0, s0_ - 3):e0_ + 3]
            para = text[text.rfind("\n\n", 0, s0_) + 1: (text.find("\n\n", e0_) + 1 or len(text) + 1) - 1]
            if re.search(r"[\\$^_{}|=<>+*/∑∫√]|\d", ctx) or not alpha(vn[i1:i2]):
                why["math_or_numbers_in_run"] += 1
                continue
            from v2_rules import para_type
            if para_type(para.strip()) != "prose":
                why["not_prose_paragraph"] += 1
                continue
            if lb >= 4 and la >= 4 and q >= 0.8 and "\n\n" not in span:
                s0 = vt[i1][1]
                e0 = vt[i2 - 1][2]
                # extend over trailing punctuation/space up to the next token so no double spaces remain
                nxt = vt[i2][1] if i2 < len(vt) else e0
                e1 = e0 + len(re.match(r"[\s,;:.)\]»”\"'-]*", text[e0:nxt]).group())
                patches.append({"category": "UNSUPPORTED_ADDITION", "pos": s0, "old": text[s0:e1], "new": "",
                                "before": text[max(0, s0 - 60):s0], "after": text[e1:e1 + 60],
                                "anchor_tokens": [lb, la], "v2_tokens": i2 - i1})
                fixes += 1
        if not real:
            out["UNSUPPORTED_ADDITION"] = ("resolved_false_positive", dict(res, why=dict(why)))
        elif fixes == len(real):
            out["UNSUPPORTED_ADDITION"] = ("confirmed_patched", dict(res, runs=len(real), why=dict(why)))
        else:
            out["UNSUPPORTED_ADDITION"] = ("confirmed_unpatchable", dict(res, runs=len(real), patched=fixes,
                                                                          why=dict(why)))

    # ---------------------------------------------------------------- NUMBER_MISMATCH
    if "NUMBER_MISMATCH" in kinds:
        eqk = [k for k, o in enumerate(ops) if o[0] == "equal"]
        short_lines = {l.strip() for l in src.split("\n") if len(l.strip()) <= 6}
        diff = Counter()
        if eqk:
            for op, i1, i2, j1, j2 in ops[eqk[0]:eqk[-1] + 1]:
                if op == "equal":
                    continue
                diff.update("v2:" + x for x in vn[i1:i2] if x[:1].isdigit())
                diff.update("src:" + x for x in src_n[j1:j2] if x[:1].isdigit() and x != str(pno)
                            and x not in short_lines)
        fixes, unp = 0, 0
        for item in nums:
            if item[0] == "sub":
                _, k, i1, j1, lb, la = item
                old, new = vt[i1][0], st[j1][0]
                s0, e0 = vt[i1][1], vt[i1][2]
                ctx = text[max(0, s0 - 3):e0 + 3]
                do, dn = re.sub(r"\D", "", old), re.sub(r"\D", "", new)
                one_digit = (len(do) == len(dn) and sum(x != y for x, y in zip(do, dn)) == 1) or \
                            (abs(len(do) - len(dn)) == 1 and (do in dn or dn in do) and min(len(do), len(dn)) >= 2)
                if (lb >= 3 and la >= 3 and q >= 0.75 and not re.search(r"[$^_{}\\]", ctx)
                        and alpha(vn[max(0, i1 - 3):i1]) and alpha(vn[i1 + 1:i1 + 4])
                        and alpha(src_n[max(0, j1 - 3):j1]) and alpha(src_n[j1 + 1:j1 + 4])
                        and len(re.findall(r"[.,]", old)) == len(re.findall(r"[.,]", new)) and one_digit
                        and new != str(pno)):
                    patches.append({"category": "NUMBER_MISMATCH", "pos": s0, "old": old, "new": new,
                                    "before": text[max(0, s0 - 60):s0], "after": text[e0:e0 + 60],
                                    "anchor_tokens": [lb, la]})
                    fixes += 1
                else:
                    unp += 1
            else:
                _, k, i1, j1, lb, la, j2 = item
                line = src[src.rfind("\n", 0, st[j1][1]) + 1: (src.find("\n", st[j1][1]) + 1 or len(src) + 1) - 1]
                if (lb >= 3 and la >= 3 and q >= 0.75 and i1 < len(vt) and alpha(vn[max(0, i1 - 3):i1])
                        and alpha(vn[i1:i1 + 3]) and alpha(src_n[max(0, j1 - 3):j1]) and alpha(src_n[j2:j2 + 3])
                        and re.sub(r"\d+", "#", norm(line.strip())) not in run_lines):
                    pos = vt[i1][1]
                    newtxt = src[st[j1][1]:st[j2][1]] if j2 < len(st) else src[st[j1][1]:st[j2 - 1][2]] + " "
                    newtxt = re.sub(r"\s+", " ", newtxt)
                    if not newtxt.strip() or re.search(r"[\ue000-\uf8ff\ufffd]", newtxt):
                        unp += 1
                        continue
                    patches.append({"category": "NUMBER_MISMATCH", "pos": pos, "old": "", "new": newtxt,
                                    "before": text[max(0, pos - 60):pos], "after": text[pos:pos + 60],
                                    "anchor_tokens": [lb, la]})
                    fixes += 1
                else:
                    unp += 1
        if not diff:
            out["NUMBER_MISMATCH"] = ("resolved_false_positive", dict(res, why="numbers_agree_in_aligned_span"))
        elif fixes and sum(diff.values()) <= 2 * fixes:
            out["NUMBER_MISMATCH"] = ("confirmed_patched", dict(res, fixes=fixes, diff=sum(diff.values())))
        else:
            out["NUMBER_MISMATCH"] = ("confirmed_unpatchable", dict(res, fixes=fixes, unanchored=unp,
                                                                     diff=sum(diff.values())))

    # ---------------------------------------------------------------- SCRIPT_CHANGED
    if "SCRIPT_CHANGED" in kinds:
        def cshare(ts):
            c = sum(1 for t in ts for ch in t if "\u0400" <= ch <= "\u04ff")
            l = sum(1 for t in ts for ch in t if "a" <= ch <= "z")
            return c / max(1, c + l)
        sv, ss = cshare(vn), cshare(src_n)
        res.update(v2_cyr=round(sv, 3), src_cyr=round(ss, 3))
        if abs(sv - ss) < 0.3:
            out["SCRIPT_CHANGED"] = ("resolved_false_positive", dict(res, why="scripts_agree"))
        else:
            tv = [translit_key(x) for x in vn]
            tsrc = [translit_key(x) for x in src_n]
            sm2 = difflib.SequenceMatcher(None, tv, tsrc, autojunk=False)
            eq = sum(j2 - j1 for op, i1, i2, j1, j2 in sm2.get_opcodes() if op == "equal")
            wv = sum(1 for x in vn if not x.isdigit())
            ratio = eq / max(1, len(vn))
            res.update(translit_ratio=round(ratio, 3))
            if ratio >= 0.97 and q >= 0.8 and wv >= 20:
                n = 0
                for op, i1, i2, j1, j2 in sm2.get_opcodes():
                    if op != "equal":
                        continue
                    for d in range(i2 - i1):
                        o, s0, e0 = vt[i1 + d]
                        nw = st[j1 + d][0]
                        if o != nw and not o.isdigit():
                            patches.append({"category": "SCRIPT_CHANGED", "pos": s0, "old": o, "new": nw,
                                            "before": text[max(0, s0 - 40):s0], "after": text[e0:e0 + 40],
                                            "anchor_tokens": [i2 - i1, i2 - i1]})
                            n += 1
                out["SCRIPT_CHANGED"] = ("confirmed_patched", dict(res, tokens=n))
            else:
                out["SCRIPT_CHANGED"] = ("confirmed_unpatchable", res)
    return out, patches


def work(item):
    import fitz
    pdf, jobs = item
    out = []
    if not os.path.exists(pdf):
        return [(tid, kind, ri, pdf, pg, "pdf_unreadable", {"why": "source volume or file missing"}, []) for
                tid, kind, ri, pg, rows, neigh in jobs]
    try:
        doc = fitz.open(pdf)
    except Exception as e:
        return [(tid, kind, ri, pdf, pg, "pdf_unreadable", {"why": type(e).__name__}, []) for
                tid, kind, ri, pg, rows, neigh in jobs]
    bypage = defaultdict(list)
    for j in jobs:
        bypage[(j[3], tuple(j[4]))].append(j)
    for (pg, rows), js in bypage.items():
        if not pg or not 1 <= pg <= len(doc):
            out += [(tid, kind, ri, pdf, pg, "not_located", {"why": "page_out_of_range"}, []) for
                    tid, kind, ri, pg, rows_, neigh in js]
            continue
        text = "\n\n".join(v2_text(r) for r in rows)
        neigh = " ".join(v2_text(r) for r in js[0][5])
        try:
            imgs = bool(doc[pg - 1].get_images(full=False))
            res, patches = check_page(doc, pg, {j[1].split(":", 1)[1] for j in js}, text, neigh, imgs)
        except Exception as e:
            res, patches = {j[1].split(":", 1)[1]: ("error", {"why": f"{type(e).__name__}: {e}"[:200]}) for j in js}, []
        for tid, kind, ri, pg_, rows_, neigh_ in js:
            code = kind.split(":", 1)[1]
            r, d = res.get(code, ("error", {"why": "no result"}))
            mine = [dict(p, v2_rows=list(rows)) for p in patches if p["category"] in (code, "MODEL_CANDIDATE:" + code)]
            out.append((tid, kind, ri, pdf, pg, r, d, mine))
    doc.close()
    return out


def build_offsets():
    if OFFS.exists():
        return
    offs, pos = [], 0
    with open(V2, "rb") as f:
        for line in f:
            offs.append(pos)
            pos += len(line)
    OFFS.write_text(json.dumps(offs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--refresh", action="store_true", help="with --candidates-only: regenerate all candidates")
    ap.add_argument("--candidates-only", action="store_true",
                    help="re-run CONTENT_OMISSION pages and store only model candidates (page_checks/patches untouched)")
    a = ap.parse_args()
    if not Path("/mnt/external_ssd/Uzbek_Pretraining_Corpus").is_dir():
        sys.exit("source volume not mounted: pausing without changing any classification")
    build_offsets()
    v1to2, doc_rows = defaultdict(list), defaultdict(list)
    for line in open(PROV, encoding="utf-8"):
        d = json.loads(line)
        v1to2[d["v1_row_index"]].append(d["v2_row_index"])
        doc_rows[d["document_sha256"]].append(d["v2_row_index"])
    v2c = sqlite3.connect(f"file:{V2DB}?mode=ro", uri=True, timeout=60)
    c = sqlite3.connect(DB, timeout=60)
    c.execute("CREATE TABLE IF NOT EXISTS model_candidates(cand_id TEXT PRIMARY KEY, task_id TEXT, category TEXT, v2_row INTEGER, "
              "pdf TEXT, page INTEGER, payload TEXT, state TEXT, created REAL)")
    ap_refresh = "--refresh" in sys.argv
    if a.candidates_only:
        want = {r[0] for r in c.execute("SELECT task_id FROM page_checks WHERE kind='page:CONTENT_OMISSION' AND result='confirmed_unpatchable'")}
        done = set() if ap_refresh else {r[0] for r in c.execute("SELECT DISTINCT task_id FROM model_candidates")}
    else:
        done = {r[0] for r in c.execute("SELECT task_id FROM page_checks WHERE result NOT IN ('pdf_unreadable','error')")}
    tasks = [t for t in v2c.execute("SELECT task_id, kind, row_index, pdf, page, doc_sha, state FROM model_tasks "
                                    "WHERE kind LIKE 'page:%' AND state <> 'accepted'") if t[0] not in done]
    if a.candidates_only:
        tasks = [t for t in v2c.execute("SELECT task_id, kind, row_index, pdf, page, doc_sha, state FROM model_tasks "
                                        "WHERE kind='page:CONTENT_OMISSION'") if t[0] in want and t[0] not in done]
    if a.limit:
        tasks = tasks[:a.limit]
    by_pdf = defaultdict(list)
    for tid, kind, ri, pdf, pg, dsha, state in tasks:
        rows = v1to2.get(ri) or []
        if not rows:
            c.execute("INSERT OR REPLACE INTO page_checks VALUES (?,?,?,?,?,?,?,?)",
                      (tid, kind, None, pdf, pg, "row_not_in_v2", json.dumps({"why": "excluded/quarantined row"}), time.time()))
            continue
        allr = sorted(doc_rows[dsha])
        k0, k1 = allr.index(rows[0]), allr.index(rows[-1])
        neigh = [allr[x] for x in (k0 - 1, k1 + 1) if 0 <= x < len(allr)]
        by_pdf[pdf].append((tid, kind, ri, pg, rows, neigh))
    c.commit()
    items = sorted(by_pdf.items(), key=lambda kv: -len(kv[1]))
    print(f"[v3-pagecheck] {len(tasks)} tasks in {len(items)} PDFs", flush=True)
    t0, n, stat = time.time(), 0, Counter()
    with ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(work, items, chunksize=1):
            for tid, kind, ri, pdf, pg, r, d, patches in res:
                if r == "pdf_unreadable":
                    stat["pdf_unreadable"] += 1
                    continue                       # never classify while the source is unavailable
                if a.candidates_only:
                    for z, p in enumerate(x for x in patches if x["category"].startswith("MODEL_CANDIDATE")):
                        c.execute("INSERT OR REPLACE INTO model_candidates VALUES (?,?,?,?,?,?,?,?,?)",
                                  (f"{tid}:{z}", tid, "CONTENT_OMISSION", p["v2_rows"][0], pdf, pg,
                                   json.dumps({k: v for k, v in p.items() if k != "category"}, ensure_ascii=False),
                                   "candidate", time.time()))
                        stat["candidates"] += 1
                    stat["pages"] += 1
                    continue
                c.execute("INSERT OR REPLACE INTO page_checks VALUES (?,?,?,?,?,?,?,?)",
                          (tid, kind, (d.get("v2_rows") or [None])[0] if isinstance(d, dict) else None, pdf, pg, r,
                           json.dumps(d, ensure_ascii=False), time.time()))
                c.execute("DELETE FROM patches WHERE patch_id LIKE ?", (f"pg:{tid}:%",))
                patches = [x for x in patches if not x["category"].startswith("MODEL_CANDIDATE")]
                for z, p in enumerate(patches):
                    c.execute("INSERT OR REPLACE INTO patches VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                              (f"pg:{tid}:{z}", p["v2_rows"][0], None, p["category"], "source_align", p["old"], p["new"],
                               json.dumps({k: v for k, v in p.items() if k not in ("old", "new", "category")},
                                          ensure_ascii=False), "proposed", None, time.time()))
                stat[f"{kind}:{r}"] += 1
                stat["patches:" + kind] += len(patches)
            n += 1
            if n % 200 == 0:
                c.commit()
                print(f"[v3-pagecheck] {n}/{len(items)} PDFs {time.time() - t0:.0f}s", flush=True)
                c.execute("INSERT OR REPLACE INTO meta VALUES ('pagecheck_progress', ?)",
                          (json.dumps({"pdfs_done": n, "pdfs": len(items), "updated": time.time(), "stat": stat}),))
    c.execute("INSERT OR REPLACE INTO meta VALUES ('pagecheck', ?)",
              (json.dumps({"version": VERSION, "stat": stat, "seconds": round(time.time() - t0)}),))
    c.commit()
    print(json.dumps(stat, indent=1))


if __name__ == "__main__":
    main()
