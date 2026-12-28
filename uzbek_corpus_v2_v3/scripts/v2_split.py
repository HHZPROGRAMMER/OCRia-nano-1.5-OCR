#!/usr/bin/env python3
"""Long-row inspection (> 32,768 Gemma tokens): split only at natural section headings that are verified in
the original PDF (heading text found on a page of the row, set in a larger or bold font than the page's body
text). No split by length. Unverifiable rows stay whole and are reported. Read-only on PDFs; zero model requests."""
import json, re, statistics, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
import v2_common as C  # noqa: E402
import v2_rules as R  # noqa: E402


def _n(t):
    return re.sub(r"[\W_ʻʼ'‘’]+", " ", t.casefold()).strip()


def verify(task):
    import fitz
    ri, pdf, ps, pe, text = task
    cands = R.heading_candidates(text)
    out = {"row_index": ri, "candidates": len(cands), "verified": [], "unverified": 0, "reason": None}
    if not cands:
        out["reason"] = "no_lexical_heading_candidates"
        return out
    try:
        doc = fitz.open(pdf)
    except Exception:
        out["reason"] = "pdf_unreadable"
        return out
    with doc:
        texts = {}
        for p in range(ps, min(pe, len(doc)) + 1):
            texts[p] = _n(doc[p - 1].get_text("text"))
        if sum(len(t) for t in texts.values()) < 200 * max(1, len(texts)) * 0.2:
            out["reason"] = "no_pdf_text_layer"
            out["unverified"] = len(cands)
            return out
        dicts = {}
        for h in cands:
            key = _n(h["text"])[:48]
            if len(key) < 4:
                out["unverified"] += 1
                continue
            ok = False
            for p, t in texts.items():
                if key not in t:
                    continue
                d = dicts.get(p) or dicts.setdefault(p, doc[p - 1].get_text("dict"))
                sizes, hit = [], []
                for b in d.get("blocks", []):
                    for l in b.get("lines", []):
                        lt = "".join(s["text"] for s in l["spans"])
                        for s in l["spans"]:
                            if s["text"].strip():
                                sizes.append(round(s["size"], 1))
                        if key[:24] and _n(lt) and (_n(lt) in key or key[:24] in _n(lt)):
                            hit += [s for s in l["spans"] if s["text"].strip()]
                if not sizes or not hit:
                    continue
                body = statistics.median(sizes)
                hs = max(s["size"] for s in hit)
                bold = any((s.get("flags", 0) & 16) or "bold" in s.get("font", "").lower() for s in hit)
                if hs >= 1.12 * body or bold:
                    ok = True
                    out["verified"].append({"para": h["para"], "text": h["text"], "page": p, "level": h["level"],
                                            "size": round(hs, 1), "body": body, "bold": bool(bold)})
                    break
            if not ok:
                out["unverified"] += 1
    return out


def main():
    c = C.connect()
    c.execute("CREATE TABLE IF NOT EXISTS splits(row_index INTEGER PRIMARY KEY, detail TEXT)")
    rows = c.execute("SELECT row_index, pdf, page_start, page_end FROM rows WHERE long_row=1 AND disposition IN "
                     "('unchanged','modified')").fetchall()
    done = {r for (r,) in c.execute("SELECT row_index FROM splits")}
    sys.path.insert(0, str(HERE))
    import v2_model as M
    tasks = [(ri, pdf, ps, pe, M.row_text(c, ri)) for ri, pdf, ps, pe in rows if ri not in done]
    print(f"[v2-split] long rows {len(rows)}, to inspect {len(tasks)}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(8) as ex:
        for k, res in enumerate(ex.map(verify, tasks, chunksize=2), 1):
            c.execute("INSERT OR REPLACE INTO splits VALUES (?,?)", (res["row_index"], json.dumps(res, ensure_ascii=False)))
            if k % 25 == 0:
                c.commit()
                print(f"[v2-split] {k}/{len(tasks)} rows inspected ({time.time() - t0:.0f}s)", flush=True)
    c.commit()
    agg = {"long_rows": len(rows), "rows_with_verified_boundaries": 0, "verified_boundaries": 0, "reasons": {}}
    for (d,) in c.execute("SELECT detail FROM splits"):
        d = json.loads(d)
        if d["verified"]:
            agg["rows_with_verified_boundaries"] += 1
            agg["verified_boundaries"] += len(d["verified"])
        elif d["reason"]:
            agg["reasons"][d["reason"]] = agg["reasons"].get(d["reason"], 0) + 1
        else:
            agg["reasons"]["candidates_not_verified_in_pdf"] = agg["reasons"].get("candidates_not_verified_in_pdf", 0) + 1
    c.execute("INSERT OR REPLACE INTO meta VALUES ('long_rows', ?)", (json.dumps(agg),))
    c.commit()
    print(f"[v2-split] done {agg}", flush=True)


if __name__ == "__main__":
    main()
