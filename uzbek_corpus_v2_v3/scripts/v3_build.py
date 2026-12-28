#!/usr/bin/env python3
"""Build the V3 candidate from the frozen V2 export + verified V3 evidence. V2 is never modified.

Order per row: (1) anchored source patches (v3_pagecheck), (2) font-verified PUA maps (v3_fontmap/v3_pua),
(3) V3-RULES (controls, Roman numerals, legacy-font slots, apostrophes). Every stage is validated per
paragraph and reverted for that paragraph on any regression (new detector code, more LaTeX errors, digit
change outside a NUMBER patch, new PUA/U+FFFD/control, NFC). Rows with unresolved CRITICAL corruption go to
a separate quarantine file, not the training export. Tokens are recounted only for rows whose text changed
(pinned Gemma tokenizer); all other rows keep their exact V2 token counts."""
import argparse, hashlib, json, os, re, shutil, sqlite3, sys, time, unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
W = HERE.parent
V2DIR = W / "final_dataset" / "v2"
V2 = V2DIR / "uzbek_corpus_active_phase_v2.jsonl"
OUT = W / "final_dataset" / "v3"
DB = W / "checkpoints" / "v3.sqlite"
NAME = "uzbek_corpus_active_phase_v3.jsonl"
VERSION = "V3-BUILD-v1.0"
PUA = re.compile(r"[\ue000-\uf8ff\U000f0000-\U0010fffd]")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def log(m):
    print(f"[v3-build {time.strftime('%H:%M:%S')}] {m}", flush=True)


# ----------------------------------------------------------------------------- worker side
_R = _V = _tok = None


def _init():
    global _R, _V, _tok
    import v2_rules as R
    import v3_rules as V
    _R, _V = R, V
    from transformers import AutoTokenizer
    import v2_common as C
    _tok = AutoTokenizer.from_pretrained(str(C.TOKENIZER), local_files_only=True)


def codes(p):
    pt = _R.para_type(p)
    c = {code for code, sev in _R.detect(p, pt, "uzbek") if sev != "info"}
    le = len(_R.latex_errors(p, pt)) if ("$" in p or "\\" in p) else 0
    return c, le


def critical(p):
    pt = _R.para_type(p)
    return [code for code, sev in _R.detect(p, pt, "uzbek") if sev == "critical"]


def regress(old, new, allow_digits=False, allow_codes=()):
    if old == new:
        return None
    if unicodedata.normalize("NFC", new) != new:
        new = unicodedata.normalize("NFC", new)
    if len(PUA.findall(new)) > len(PUA.findall(old)) or new.count("\ufffd") > old.count("\ufffd") \
            or len(CONTROL.findall(new)) > len(CONTROL.findall(old)):
        return "new_pua_fffd_or_control"
    if not allow_digits and re.findall(r"\d", _R.decode_pua_for_compare(old)) != re.findall(r"\d", _R.decode_pua_for_compare(new)):
        return "digit_change"
    (co, lo), (cn, ln) = codes(old), codes(new)
    if (cn - co) - set(allow_codes):
        return "new_detector_code:" + ",".join(sorted((cn - co) - set(allow_codes)))
    if ln > lo:
        return "more_latex_errors"
    return None


def locate(text, p):
    ev = p["evidence"]
    b, a, old = ev.get("before", ""), ev.get("after", ""), p["old"]
    pos = ev.get("pos")
    if pos is not None and text[pos - len(b):pos] == b and text[pos:pos + len(old)] == old and \
            text[pos + len(old):pos + len(old) + len(a)] == a:
        return pos
    key = b + old + a
    k = text.find(key)
    if k < 0 or text.find(key, k + 1) >= 0:
        return None
    return k + len(b)


def process(chunk):
    out = []
    for i, line, patches, pua_map, lang, doc_legacy in chunk:
        text = json.loads(line)["text"]
        orig = text
        applied, rejected, rc = [], [], Counter()
        # (1) source patches, right-to-left, no overlaps
        taken = []
        locs = []
        for p in patches:
            pos = locate(text, p)
            if pos is None:
                rejected.append((p["patch_id"], "location_not_unique_or_changed"))
                continue
            locs.append((pos, p))
        for pos, p in sorted(locs, key=lambda x: -x[0]):
            end = pos + len(p["old"])
            if any(not (end <= s or pos >= e) for s, e in taken) or any(pos == s == e for s, e in taken):
                rejected.append((p["patch_id"], "overlaps_other_patch"))
                continue
            ps, pe = text.rfind("\n\n", 0, pos) + 2 if text.rfind("\n\n", 0, pos) >= 0 else 0, text.find("\n\n", end)
            pe = len(text) if pe < 0 else pe
            para_old = text[ps:pe]
            para_new = para_old[:pos - ps] + p["new"] + para_old[end - ps:]
            para_new = re.sub(r"  +", " ", para_new) if p["category"] == "UNSUPPORTED_ADDITION" else para_new
            why = regress(para_old, para_new, allow_digits=p["category"] in ("NUMBER_MISMATCH", "CONTENT_OMISSION",
                                                                             "UNSUPPORTED_ADDITION"))
            if p["category"] == "NUMBER_MISMATCH" and why is None:
                if re.sub(r"\d", "", para_old) != re.sub(r"\d", "", para_new) and p["old"]:
                    why = "number_patch_changed_non_digits"
            if why:
                rejected.append((p["patch_id"], why))
                continue
            text = text[:ps] + para_new + text[pe:]
            taken = [(s + (len(para_new) - len(para_old)) if s >= end else s,
                      e + (len(para_new) - len(para_old)) if e >= end else e) for s, e in taken]
            taken.append((pos, pos + len(p["new"])))
            applied.append(p["patch_id"])
            rc["SOURCE:" + p["category"]] += 1
        # (2) PUA font maps + (3) rules, paragraph by paragraph
        paras = text.split("\n\n")
        for k, p in enumerate(paras):
            q = p
            if pua_map and PUA.search(q):
                n = sum(1 for ch in q if str(ord(ch)) in pua_map)
                cand = "".join(pua_map.get(str(ord(ch)), ch) for ch in q)
                why = regress(q, cand, allow_digits=True)    # digits may appear only from mapped Symbol digits
                if why:
                    rc["PUA_rejected:" + why.split(":")[0]] += 1
                else:
                    q = cand
                    rc["PUA_FONT_MAP"] += n
            cand, k_rules = _V.apply(q, lang, doc_legacy)
            if cand != q:
                why = regress(q, cand)
                if why:
                    rc["RULES_rejected:" + why.split(":")[0]] += 1
                else:
                    q = cand
                    rc.update(k_rules)
            paras[k] = q
        text = unicodedata.normalize("NFC", "\n\n".join(paras))
        crit = sorted({c for p in text.split("\n\n") for c in critical(p)})
        tokens = len(_tok(text, add_special_tokens=False)["input_ids"]) if text != orig else None
        out.append((i, text if text != orig else None, applied, rejected, dict(rc), crit, tokens))
    return out


# ----------------------------------------------------------------------------- main side
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def doc_legacy_established(c, prov):
    """Document-level legacy-font mapping: aggregated lexicon evidence over all of a document's rows."""
    from uzbek_corpus.pipeline import quality_recovery as qr
    import v3_rules as V
    rows = {r for (r,) in c.execute("SELECT DISTINCT v2_row FROM findings WHERE code='LEGACY_FONT_RESIDUE'")}
    docs = {prov[r]["document_sha256"] for r in rows}
    want = {i for i, d in prov.items() if d["document_sha256"] in docs}
    ev = defaultdict(lambda: [0, 0])
    with open(V2, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i not in want:
                continue
            t, _ = V.fix_roman(json.loads(line)["text"], "prose")
            for p in t.split("\n\n"):
                e = qr.legacy_evidence(p)
                if e:
                    d = ev[prov[i]["document_sha256"]]
                    d[0] += e["scored"]
                    d[1] += e["lexicon_hits"]
    est = {d for d, (s, h) in ev.items() if s >= 30 and h / s >= 0.6}
    return est, {d: v for d, v in ev.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--test", type=int, default=0, help="first N rows into the scratch dir; no checkpoint writes")
    a = ap.parse_args()
    t0 = time.time()
    c = sqlite3.connect(DB, timeout=60)
    prov = {}
    with open(V2DIR / "section_provenance.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            prov[d["v2_row_index"]] = d
    log(f"V2 rows {len(prov)}")
    est, legacy_ev = doc_legacy_established(c, prov)
    log(f"documents with established legacy-font mapping: {len(est)} of {len(legacy_ev)} with legacy evidence")
    patches = defaultdict(list)
    for pid, r, cat, old, new, ev in c.execute("SELECT patch_id, v2_row, category, old, new, evidence FROM patches "
                                               "WHERE (method IN ('source_align','python_place3','model_generic') AND state IN ('proposed','accepted'))"):
        patches[r].append({"patch_id": pid, "category": cat, "old": old, "new": new, "evidence": json.loads(ev)})
    pua = {r: json.loads(n) for r, n in c.execute("SELECT v2_row, new FROM patches WHERE category='PUA' AND method='font_map'")}
    log(f"source patches {sum(len(v) for v in patches.values())} in {len(patches)} rows; PUA maps {len(pua)} rows")
    stage = Path(os.environ.get("V3_TEST_DIR", "/tmp/v3_test")) if a.test else OUT.parent / "v3.partial"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    fo = open(stage / NAME, "w", encoding="utf-8")
    fq = open(stage / "quarantine_critical.jsonl", "w", encoding="utf-8")
    fprov = open(stage / "section_provenance.jsonl", "w", encoding="utf-8")
    fhist = open(stage / "v3_patch_history.jsonl", "w", encoding="utf-8")
    frej = open(stage / "v3_rejected_patches.jsonl", "w", encoding="utf-8")
    by_id = {p["patch_id"]: (r, p) for r, ps in patches.items() for p in ps}

    def chunks(size=1500):
        buf = []
        with open(V2, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if a.test and i >= a.test:
                    break
                d = prov[i]
                buf.append((i, line, patches.get(i, []), pua.get(i), d["language"], d["document_sha256"] in est))
                if len(buf) >= size:
                    yield buf
                    buf = []
        if buf:
            yield buf

    st = Counter()
    seen = set()
    v3i = 0
    tokens_total = 0
    chars_total = 0
    rowstate = []
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        for res in ex.map(process, chunks()):
            for i, new, applied, rejected, rc, crit, ntok in res:
                d = dict(prov[i])
                st.update(rc)
                st["rows_changed"] += new is not None
                for pid in applied:
                    r, p = by_id[pid]
                    fhist.write(json.dumps({"patch_id": pid, "v2_row_index": i, "section_id": d["section_id"],
                                            "category": p["category"], "method": "source_align", "old": p["old"],
                                            "new": p["new"], "evidence": p["evidence"], "pdf_path": d["pdf_path"]},
                                           ensure_ascii=False) + "\n")
                    rowstate.append((pid, "accepted", None))
                for pid, why in rejected:
                    r, p = by_id[pid]
                    frej.write(json.dumps({"patch_id": pid, "v2_row_index": i, "category": p["category"], "reason": why,
                                           "old": p["old"], "new": p["new"]}, ensure_ascii=False) + "\n")
                    rowstate.append((pid, "rejected", why))
                    st["patch_rejected:" + p["category"] + ":" + why.split(":")[0]] += 1
                d.update(v3_rules=RULES_TAG, v3_changes=rc, v3_source_patches=applied)
                _write((i, new, d, crit, ntok), fo, fq, fprov, st, seen)
    for f in (fo, fq, fprov, fhist, frej):
        f.close()
    if not a.test:
        c.executemany("UPDATE patches SET state=?, reason=? WHERE patch_id=?", [(s, w, p) for p, s, w in rowstate])
        c.commit()
    st["seconds"] = round(time.time() - t0)
    (stage / "build_stats.json").write_text(json.dumps({"version": VERSION, "rules": RULES_TAG, "stats": st,
                                                        "legacy_docs_established": len(est)}, indent=1, ensure_ascii=False))
    if not a.test:
        c.execute("INSERT OR REPLACE INTO meta VALUES ('build', ?)", (json.dumps({"version": VERSION, "stats": st,
                                                                             "finished": time.time()}),))
        c.commit()
    log(json.dumps({k: v for k, v in st.items() if not k.startswith("patch_rejected")}, ensure_ascii=False)[:3000])


RULES_TAG = "V3-RULES-v1.1+V3-FONTMAP-v1.0+V3-PAGECHECK-v1.0"
_V2_FH = None


def _v2_line(i):
    global _V2_FH, _OFF
    if _V2_FH is None:
        _V2_FH = open(V2, "rb")
        _OFF = json.loads((W / "checkpoints" / "v3_v2_offsets.json").read_text())
    _V2_FH.seek(_OFF[i])
    return json.loads(_V2_FH.readline())["text"]


def _write(rec, fo, fq, fprov, st, seen):
    i, new, d, crit, ntok = rec
    text = new if new is not None else _v2_line(i)
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    tokens = ntok if new is not None else d["tokens"]
    d.update(content_sha256=h, chars=len(text), tokens=tokens, v3_text_changed=new is not None)
    if crit:
        d.update(v3_disposition="quarantined_critical", v3_critical_codes=crit)
        fq.write(json.dumps({"text": text, "v2_row_index": i, "section_id": d["section_id"], "critical": crit},
                            ensure_ascii=False) + "\n")
        st["quarantined_critical_rows"] += 1
        st["quarantined_tokens"] += tokens
    elif h in seen:
        d.update(v3_disposition="exact_duplicate_excluded")
        st["exact_duplicates_excluded"] += 1
    else:
        seen.add(h)
        d.update(v3_disposition="training_export", v3_row_index=st["rows"])
        fo.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
        st["rows"] += 1
        st["tokens"] += tokens
        st["chars"] += len(text)
    fprov.write(json.dumps(d, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
