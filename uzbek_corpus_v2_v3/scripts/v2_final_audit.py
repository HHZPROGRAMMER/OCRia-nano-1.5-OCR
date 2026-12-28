#!/usr/bin/env python3
"""Independent final streaming audit: identical detectors over V1 and a V2 JSONL (paragraph-level counts).
Reports measurable residual errors; it does not modify any dataset."""
import json, re, sys, unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
import v2_rules as R  # noqa: E402

ASCII_APOS = re.compile(r"(?<![A-Za-z])[OoGg]['`‘’](?=[a-z])")      # oʻ/gʻ written with a non-U+02BB apostrophe
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
REASONING = re.compile(r"</?think>|<\|im_start\|>|\bAs an AI\b|\bLet me think\b", re.I)


def count_chunk(lines):
    c = Counter()
    for line in lines:
        t = json.loads(line)["text"]
        c["rows"] += 1
        c["empty_rows"] += not t.strip()
        c["nfc_violations_rows"] += unicodedata.normalize("NFC", t) != t
        c["replacement_chars"] += t.count("\ufffd")
        c["pua_chars"] += len(R.PUA.findall(t))
        c["control_chars"] += len(CONTROL.findall(t))
        c["metadata_leak_rows"] += bool(R.LEAK.search(t))
        c["reasoning_trace_rows"] += bool(REASONING.search(t))
        c["non_u02bb_oʻ_gʻ_apostrophes"] += len(ASCII_APOS.findall(t))
        for p in t.split("\n\n"):
            pt = R.para_type(p)
            c["paragraphs"] += 1
            for code, sev in R.detect(p, pt, "uzbek"):
                if sev != "info":
                    c[f"para:{code}"] += 1
            if ("$" in p or "\\" in p) and R.latex_errors(p, pt):
                c["para:LATEX_ERRORS_ANY"] += 1
    return c


def audit(path, workers=12, chunk=2000):
    tot = Counter()
    def chunks():
        buf = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                buf.append(line)
                if len(buf) >= chunk:
                    yield buf
                    buf = []
        if buf:
            yield buf
    with ProcessPoolExecutor(workers) as ex:
        for c in ex.map(count_chunk, chunks()):
            tot.update(c)
    return tot


def compare(v1_path, v2_path, workers=12):
    st = Path(v1_path).stat()
    key = f"{R.RULES_VERSION}:{st.st_size}:{int(st.st_mtime)}"
    cache = HERE.parent / "audit" / "v1_residual_counts.json"
    a = None
    if cache.exists():
        d = json.loads(cache.read_text())
        if d.get("key") == key:
            a = Counter(d["counts"])
    if a is None:                                   # V1 is immutable: audit it once per detector version
        a = audit(v1_path, workers)
        cache.write_text(json.dumps({"key": key, "counts": dict(a)}))
    b = audit(v2_path, workers)
    keys = sorted(set(a) | set(b))
    return {"counts": {k: {"v1": a.get(k, 0), "v2": b.get(k, 0)} for k in keys},
            "note": "Same detectors on both datasets; paragraph-level counts. Measured residual errors, not a claim of zero errors.",
            "detectors": R.RULES_VERSION}


if __name__ == "__main__":
    print(json.dumps(compare(sys.argv[1], sys.argv[2]), indent=1, ensure_ascii=False))
