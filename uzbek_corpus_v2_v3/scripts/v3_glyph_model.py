#!/usr/bin/env python3
"""PUA-CROP-v2: identify unmapped PUA glyphs from rendered crops (zehnmind-26b-v41, vision, thinking disabled).

Verification: a (font, codepoint) gets a map only if >=2 crops from independent occurrences return the SAME single
character, every crop classifies it as a standalone symbol (accents / bracket pieces / unclear are never mapped),
the character is NFC-stable, not PUA/control/FFFD, and no crop disagrees. Maps go to font_maps (method
'vision_consensus'); v3_pua then applies them per row with its existing all-fonts-agree rule."""
import argparse, json, sqlite3, sys, threading, time, unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
W = HERE.parent
DB = W / "checkpoints" / "v3.sqlite"
CROPS = W / "checkpoints" / "v3_glyph_crops.jsonl"
PV = "PUA-CROP-v2"
SYSTEM = """You identify one glyph in an image crop from a PDF page. The glyph is inside the thin red box.
Return the single Unicode character that the boxed glyph shows, and classify it:
- standalone_symbol: a complete symbol on its own (e.g. a bullet, arrow, check mark, operator, letter-like symbol)
- accent_or_combining: a mark placed over/under another character (vector arrow, bar, hat, dot, tilde)
- bracket_or_delimiter_piece: part of a tall bracket, brace, radical or integral assembled from pieces
- unclear: the box is empty, the glyph is not visible, or you are not certain
Never guess. If not certain, use unclear with char "". The red box itself is not part of the glyph."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["kind", "char"],
          "properties": {"kind": {"type": "string", "enum": ["standalone_symbol", "accent_or_combining",
                                                              "bracket_or_delimiter_piece", "unclear"]},
                         "char": {"type": "string"}}}


def payload(d):
    txt = f"Font name: {d['font']}. Native text of the line (the boxed glyph is shown as ⟦?⟧):\n{d['line'][:200]}"
    return {"temperature": 0, "max_tokens": 40,
            "response_format": {"type": "json_schema", "json_schema": {"name": "glyph", "strict": True, "schema": SCHEMA}},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": [{"type": "text", "text": txt},
                                                      {"type": "image_url", "image_url": {"url": "data:image/png;base64," + d["png_b64"]}}]}]}


def ok_char(ch):
    if len(ch) != 1 or unicodedata.normalize("NFC", ch) != ch:
        return False
    o = ord(ch)
    cat = unicodedata.category(ch)
    return not (0xE000 <= o <= 0xF8FF or o == 0xFFFD or cat.startswith("C") or cat.startswith("M") or ch.isspace())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, required=True)
    ap.add_argument("--concurrency", type=int, default=16)
    a = ap.parse_args()
    import v3_model
    used = v3_model.used_tokens()
    if used + a.max_tokens > 250_000_000:
        sys.exit("cap exceeds remaining cumulative budget")
    from v2_model import _post
    c = sqlite3.connect(DB, timeout=60, check_same_thread=False)
    crops = [json.loads(l) for l in open(CROPS, encoding="utf-8")]
    done = {r[0] for r in c.execute("SELECT cand_id FROM model_runs WHERE cand_id LIKE 'glyph:%' AND status!='failed'")}
    lock, st = threading.Lock(), {"sent": 0, "tokens": 0, "failed": 0, "concurrency": a.concurrency, "phase": "running",
                                  "t0": time.time(), "total": len(crops)}

    def key(d):
        return f"glyph:{d['font']}:{d['codepoint']:04X}:{Path(d['pdf']).name}:{d['page']}"

    def one(d):
        with lock:
            if st["tokens"] >= a.max_tokens:
                return d, None
        return d, _post(payload(d))
    with ThreadPoolExecutor(a.concurrency) as ex:
        for f in as_completed([ex.submit(one, d) for d in crops if key(d) not in done]):
            d, r = f.result()
            if r is None:
                continue
            tok = (r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0)
            status = "answered" if r.get("http") == 200 else "failed"
            with lock:
                st["sent"] += 1
                st["tokens"] += tok
                st["failed"] += status == "failed"
            c.execute("INSERT OR REPLACE INTO model_runs VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (key(d), PV, status, None, r.get("prompt_tokens"), r.get("completion_tokens"), r.get("latency"),
                       (r.get("content") or r.get("error") or "")[:300], None, time.time()))
            if st["sent"] % 25 == 0:
                el = time.time() - st["t0"]
                st["eta_s"] = int((st["total"] - st["sent"]) / (st["sent"] / el))
                c.execute("INSERT OR REPLACE INTO meta VALUES ('v3_model_progress_PUA', ?)", (json.dumps(dict(st, updated=time.time())),))
                c.commit()
    # consensus
    import re
    STD = re.compile(r"(?i)^(mt ?-?extra|wingdings|webdings|marlett|ipakiel|cmex|euclid|symbol|standardsym)")
    ans, pdfs = defaultdict(list), defaultdict(set)
    for d in crops:
        pdfs[(d["font"], d["codepoint"])].add((Path(d["pdf"]).name, d["pdf"]))
    for cid, resp in c.execute("SELECT cand_id, response FROM model_runs WHERE cand_id LIKE 'glyph:%' AND status='answered'"):
        _, font, cp = cid.split(":")[:3]
        try:
            j = json.loads(resp)
        except Exception:
            j = {"kind": "invalid", "char": ""}
        ans[(font, int(cp, 16))].append((j.get("kind"), j.get("char", "")))
    res = defaultdict(int)
    for (font, cp), L in ans.items():
        kinds = {k for k, _ in L}
        chars = {ch for _, ch in L}
        if len(L) >= 2 and kinds == {"standalone_symbol"} and len(chars) == 1 and ok_char(next(iter(chars))):
            tgt = next(iter(chars))
            q = ("UPDATE font_maps SET target=?, method='vision_consensus', support=?, verified=1 "
                 "WHERE font=? AND codepoint=? AND target IS NULL AND method LIKE 'unmapped%'")
            if STD.match(font):
                n = c.execute(q, (tgt, len(L), font, cp)).rowcount
            else:                                   # arbitrary subset font names: only the verified PDFs
                n = sum(c.execute(q + " AND pdf=?", (tgt, len(L), font, cp, full)).rowcount for _, full in pdfs[(font, cp)])
            res["mapped_pairs"] += 1
            res["font_map_rows_updated"] += n
        else:
            res["unresolved:" + ("accent" if "accent_or_combining" in kinds else "piece" if "bracket_or_delimiter_piece" in kinds
                                 else "single_crop" if len(L) < 2 else "disagree_or_unclear")] += 1
    st.update(phase="completed", concurrency=0, consensus=dict(res))
    c.execute("INSERT OR REPLACE INTO meta VALUES ('v3_model_progress_PUA', ?)", (json.dumps(dict(st, updated=time.time())),))
    c.commit()
    print(json.dumps(st))


if __name__ == "__main__":
    main()
