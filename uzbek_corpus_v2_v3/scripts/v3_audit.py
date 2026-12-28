#!/usr/bin/env python3
"""V3 residual audit: identical versioned detectors over V1, V2 and V3 (character / paragraph / row counts),
plus the page-task accounting from v3_pagecheck. V1 and V2 results are cached (immutable files)."""
import json, re, sqlite3, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
import v2_final_audit as A  # noqa: E402
import v2_rules as R  # noqa: E402

W = HERE.parent
AUDIT_VERSION = "V3-AUDIT-v1.0 (" + R.RULES_VERSION + " detectors)"
MIXED = re.compile(r"(?=[A-Za-z\u0400-\u04ff]*[A-Za-z])(?=[A-Za-z\u0400-\u04ff]*[\u0400-\u04ff])[A-Za-z\u0400-\u04ff]{3,}")
TALL = re.compile(r"[\u239b-\u23ad\uf0e6-\uf0ef\uf0f6-\uf0fe\uf8eb-\uf8fe]")
DATASETS = {"V1": A.Path("/home/intern/Uzbek_Corpus_Quality_Recovery/final_dataset/active_phase_raw_assembly_ASM-RAW-v1/"
                         "uzbek_corpus_active_phase_raw_assembled.jsonl"),
            "V2": W / "final_dataset" / "v2" / "uzbek_corpus_active_phase_v2.jsonl"}


def chunk(lines):
    c = A.count_chunk(lines)
    for line in lines:
        t = json.loads(line)["text"]
        c["mixed_script_words"] += len(MIXED.findall(t))
        for p in t.split("\n\n"):
            if TALL.search(p):
                c["formula_2d_flattened_paragraphs"] += 1
    return c


def audit(path, workers=12):
    tot = Counter()

    def chunks():
        buf = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                buf.append(line)
                if len(buf) >= 2000:
                    yield buf
                    buf = []
        if buf:
            yield buf
    with ProcessPoolExecutor(workers) as ex:
        for c in ex.map(chunk, chunks()):
            tot.update(c)
    return tot


def cached(name, path):
    st = Path(path).stat()
    key = f"{AUDIT_VERSION}:{st.st_size}:{int(st.st_mtime)}"
    f = W / "audit" / f"v3audit_{name}.json"
    if f.exists():
        d = json.loads(f.read_text())
        if d.get("key") == key:
            return Counter(d["counts"])
    c = audit(path)
    f.write_text(json.dumps({"key": key, "counts": dict(c)}))
    return c


def page_accounting():
    v2 = sqlite3.connect(f"file:{W / 'checkpoints' / 'v2.sqlite'}?mode=ro", uri=True)
    v3 = sqlite3.connect(f"file:{W / 'checkpoints' / 'v3.sqlite'}?mode=ro", uri=True)
    out = {}
    for kind, in v2.execute("SELECT DISTINCT kind FROM model_tasks WHERE kind LIKE 'page:%'"):
        st = dict(v2.execute("SELECT state, COUNT(*) FROM model_tasks WHERE kind=? GROUP BY state", (kind,)))
        res = dict(v3.execute("SELECT result, COUNT(*) FROM page_checks WHERE kind=? GROUP BY result", (kind,)))
        pt = dict(v3.execute("SELECT state, COUNT(*) FROM patches WHERE method IN ('source_align','python_place3','model_generic') AND state IN ('accepted','rejected') AND category=? GROUP BY state",
                             (kind.split(":", 1)[1],)))
        out[kind] = {"v1_detected_page_tasks": sum(st.values()), "v2_model_accepted": st.get("accepted", 0),
                     "v2_unresolved_page_tasks": sum(st.values()) - st.get("accepted", 0), "v3_recheck": res,
                     "v3_source_patches": pt}
    return out


def main(v3_path):
    t0 = time.time()
    counts = {k: cached(k, p) for k, p in DATASETS.items()}
    counts["V3"] = audit(v3_path)
    keys = sorted(set().union(*counts.values()))
    table = {k: {n: counts[n].get(k, 0) for n in ("V1", "V2", "V3")} for k in keys}
    out = {"audit_version": AUDIT_VERSION, "counts": table, "page_tasks": page_accounting(),
           "units": {"*_chars / *_apostrophes / mixed_script_words": "character or word occurrences",
                     "para:*": "paragraphs", "*_rows": "JSONL rows", "page_tasks": "QR page-level detections (document page)"},
           "seconds": round(time.time() - t0)}
    return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=1, ensure_ascii=False))
