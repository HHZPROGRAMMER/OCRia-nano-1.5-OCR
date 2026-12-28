#!/usr/bin/env python
"""Classify and locally recover the active-phase pages that closed without correction output.

EMPTY_PAGE_VERIFICATION pages (no OCR text) get one of:
  VERIFIED_BLANK, NATIVE_TEXT_AVAILABLE, SCANNED_TEXT (local Tesseract recovered text),
  IMAGE_ONLY, UNREADABLE, CORRUPTED_SOURCE
DYNAMIC_SPLIT_REQUIRED pages (long OCR text) get size, token and text-layer facts for
segmented recovery. Reads PDFs and OCR read-only; no model requests; CPU only.
Writes failure_recovery/no_output_pages.jsonl (+ summary).
"""
import io, json, re, sqlite3, subprocess, sys, collections
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fitz  # noqa: E402
from uzbek_corpus.config import DB  # noqa: E402
from uzbek_corpus.pipeline import quality_recovery as qr  # noqa: E402
from uzbek_corpus.pipeline.quality_recovery_worker import frozen  # noqa: E402
from uzbek_corpus.storage import load_ocr  # noqa: E402

OUT = Path("/home/intern/Uzbek_Corpus_Quality_Recovery/failure_recovery")
BLANK_INK = 0.002      # share of dark pixels at 40 dpi below which a page with no text is blank
MIN_LETTERS = 40


def ink_ratio(page):
    pix = page.get_pixmap(matrix=fitz.Matrix(40 / 72, 40 / 72), colorspace=fitz.csGRAY)
    data = pix.samples
    return sum(1 for b in data if b < 160) / max(1, len(data))


def tesseract(page):
    pix = page.get_pixmap(matrix=fitz.Matrix(250 / 72, 250 / 72), colorspace=fitz.csGRAY)
    p = subprocess.run(["tesseract", "stdin", "stdout", "-l", "uzb+uzb_cyrl+eng", "--psm", "3"],
                       input=pix.tobytes("png"), capture_output=True, timeout=180)
    return p.stdout.decode("utf-8", "replace")


def letters(t):
    return len(re.findall(r"[^\W\d_]", t or ""))


def classify(row):
    job, doc, pdf, ocr, page_no, reason = row
    rec = {"job_id": job, "document_sha256": doc, "pdf": pdf, "page": page_no, "inventory_reason": reason}
    try:
        d = fitz.open(pdf)
        page = d[page_no - 1]
    except Exception as err:
        rec.update(classification="CORRUPTED_SOURCE", detail=f"{type(err).__name__}: {err}"[:200])
        return rec
    native = page.get_text()
    raw = ""
    try:
        raw = (load_ocr(ocr).get(page_no) or {}).get("text", "") or ""
    except Exception:
        pass
    q = qr.text_layer_quality(native)
    rec.update(native_letters=letters(native), ocr_letters=letters(raw), images=len(page.get_images()),
               native_quality=q)
    if reason == "DYNAMIC_SPLIT_REQUIRED":
        rec.update(classification="LONG_PAGE", ocr_chars=len(raw), native_chars=len(native))
        return rec
    ink = ink_ratio(page)
    rec["ink_ratio"] = round(ink, 5)
    if letters(native) >= MIN_LETTERS:
        rec.update(classification="NATIVE_TEXT_AVAILABLE", recovered_text=native, recovery_method="pymupdf_text_layer")
        return rec
    if ink < BLANK_INK and letters(native) < 5:
        rec["classification"] = "VERIFIED_BLANK"
        return rec
    try:
        t = tesseract(page)
    except Exception as err:
        rec.update(classification="UNREADABLE", detail=f"tesseract {type(err).__name__}")
        return rec
    tq = qr.text_layer_quality(t)
    rec["tesseract_letters"], rec["tesseract_quality"] = letters(t), tq
    if letters(t) >= MIN_LETTERS and (tq["coverage"] or 0) >= 0.5:
        rec.update(classification="SCANNED_TEXT", recovered_text=t, recovery_method="tesseract_5_uzb+uzb_cyrl+eng")
    elif letters(t) >= MIN_LETTERS:
        rec.update(classification="UNREADABLE", detail="local OCR text has low lexicon coverage", ocr_sample=t[:300])
    else:
        rec["classification"] = "IMAGE_ONLY"
    return rec


def main():
    fjobs = frozen()[1]
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)
    rows = []
    for job, doc, pdf, ocr, ids, err in c.execute(
            "SELECT job_id, document_sha256, pdf_path, ocr_json_path, page_ids, error FROM correction_jobs "
            "WHERE status IN ('processed','needs_recovery','validated') AND output_path IS NULL"):
        if job in fjobs:
            continue
        for p in json.loads(ids):
            rows.append((job, doc, pdf, ocr, p, (err or "").split(":")[0]))
    with ProcessPoolExecutor(6) as ex:
        recs = list(ex.map(classify, rows, chunksize=4))
    summ = collections.Counter((r["inventory_reason"], r["classification"]) for r in recs)
    with open(OUT / "no_output_pages.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out = {"pages": len(recs), "by_inventory_and_class": {f"{a}|{b}": v for (a, b), v in summ.most_common()}}
    (OUT / "no_output_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
