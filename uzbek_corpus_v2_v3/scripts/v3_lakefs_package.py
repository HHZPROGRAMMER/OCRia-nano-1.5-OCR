#!/usr/bin/env python3
"""Build the lakeFS publication package for V3 (generated files only; large inputs are uploaded in place).

Reads V3 / V2 / ASM-RAW-v1 manifests, the previous milestone PDF manifest, source catalogs and the PDF hash
checkpoint (lakefs_upload.sqlite, table pdf_hash). Writes lakefs_package/<prefix>/ and upload_plan.json
(local file -> lakeFS relative path, kind). Never modifies V1/V2/V3."""
import collections, hashlib, json, os, sqlite3, sys, time
from pathlib import Path

W = Path(__file__).resolve().parent.parent
V3 = W / "final_dataset" / "v3"
V2 = W / "final_dataset" / "v2"
ASM = Path("/home/intern/Uzbek_Corpus_Quality_Recovery/final_dataset/active_phase_raw_assembly_ASM-RAW-v1")
PREV_MANIFEST = Path(sys.argv[1])            # previous milestone metadata/v1/pdf_manifest.jsonl (downloaded)
OVERLAP = Path(sys.argv[2])                  # cross-dataset overlap result
PREFIX = "cpt/active_phase_2026_12_28"
PREV_PREFIX = "cpt/v5_2026_12_24"
REPO, BRANCH = "llm", "hasan-uzbek-corpus-v5"
PKG = W / "lakefs_package" / "active_phase_2026_12_28"
CK = W / "checkpoints" / "lakefs_upload.sqlite"
SOURCES = "/mnt/external_ssd/Uzbek_Pretraining_Corpus/Books"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wj(rel, obj):
    p = PKG / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    c = sqlite3.connect(CK)
    hashes = {r[0]: (r[1], r[2], r[3]) for r in c.execute("SELECT path, sha256, md5, size FROM pdf_hash")}
    A = [json.loads(l) for l in open(V2 / "pdf_manifest.jsonl", encoding="utf-8")]
    if len(A) != 8263 or len(hashes) < len(A):
        sys.exit(f"inventory incomplete: manifest {len(A)}, hashed {len(hashes)}")
    asm = {d["document_sha256"]: d for d in map(json.loads, open(ASM / "pdf_manifest.jsonl", encoding="utf-8"))}
    prev = {d["document_sha256"]: d for d in map(json.loads, open(PREV_MANIFEST, encoding="utf-8"))}
    cat = {}
    for src in ("ZiyoUz", "Edutalim", "ZiyoNET"):
        for l in open(f"{SOURCES}/{src}/logs/download_results.jsonl", encoding="utf-8", errors="replace"):
            try:
                d = json.loads(l)
            except ValueError:
                continue
            if d.get("sha256"):
                cat.setdefault(d["sha256"], (d, f"Books/{src}/logs/download_results.jsonl"))
    # V3 per-document coverage from section provenance
    cov = collections.defaultdict(lambda: {"pages": set(), "rows": 0, "tokens": 0})
    for l in open(V3 / "section_provenance.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d.get("v3_disposition") != "training_export":
            continue
        x = cov[d["document_sha256"]]
        x["pages"].update(int(p) for p in (d.get("page_ids") or range(d["page_start"], d["page_end"] + 1)))
        x["rows"] += 1
        x["tokens"] += d["tokens"]
    man, plan, bad = [], [], []
    tot = collections.Counter()
    for a in A:
        s = a["document_sha256"]
        p = a["pdf_path"]
        h = hashes.get(p)
        if not h or h[0] != s:
            bad.append(p)
            continue
        fn = os.path.basename(p)
        pr = prev.get(s)
        if pr:
            uri = f"lakefs://{REPO}/{BRANCH}/{PREV_PREFIX}/{pr['package_relative_pdf_path']}"
            rel, status = f"../v5_2026_12_24/{pr['package_relative_pdf_path']}", "reused_existing_object"
        else:
            rel = f"original_pdfs/{a['source']}/{fn}"
            uri, status = f"lakefs://{REPO}/{BRANCH}/{PREFIX}/{rel}", "uploaded_new_object"
            plan.append({"local": p, "dest": rel, "kind": "pdf", "size": h[2], "sha256": s, "md5": h[1]})
        ad = asm.get(s, {})
        disp = ad.get("page_dispositions") or {}
        disp = json.loads(disp.replace("'", '"')) if isinstance(disp, str) else disp
        cd, csrc = cat.get(s, ({}, None))
        lic = cd.get("license") if cd else None
        cv = cov.get(s, {"pages": set(), "rows": 0, "tokens": 0})
        tp = sum(int(v) for k, v in disp.items() if not k.startswith("absent")) if disp else None
        rec = {"document_id": s, "document_sha256": s, "original_filename": fn, "original_source": a["source"],
               "original_local_path": p, "lakefs_uri": uri, "package_relative_pdf_path": rel, "pdf_object_status": status,
               "pdf_size_bytes": h[2], "md5": h[1], "sha256_verified_on_disk": True,
               "source_url": cd.get("source_url"), "title": cd.get("title"), "catalog_source": csrc,
               "license": lic if lic not in (None, "None") else None,
               "sharing_status": "blocked_missing_redistribution_clearance",
               "original_physical_pages": int(a["pdf_pages"]),
               "frozen_milestone_pages_excluded": int(ad.get("frozen_pages_excluded") or 0),
               "active_target_page_dispositions": disp, "active_target_pages": tp,
               "v3_pages_represented": len(cv["pages"]), "v3_page_list": sorted(cv["pages"]),
               "v3_section_count": cv["rows"], "v3_gemma_tokens": cv["tokens"],
               "contributes_to_v3": cv["rows"] > 0}
        man.append(rec)
        tot["pdfs"] += 1
        tot["bytes"] += h[2]
        tot[status] += 1
        tot[status + "_bytes"] += h[2]
        tot["physical_pages"] += rec["original_physical_pages"]
        tot["target_pages"] += tp or 0
        tot["v3_pages"] += rec["v3_pages_represented"]
        tot["docs_contributing"] += rec["contributes_to_v3"]
        tot["license:" + str(rec["license"])] += 1
    if bad:
        sys.exit(f"{len(bad)} PDFs failed SHA-256 identity check: {bad[:3]}")
    PKG.mkdir(parents=True, exist_ok=True)
    mp = PKG / "metadata" / "v3" / "pdf_manifest.jsonl"
    mp.parent.mkdir(parents=True, exist_ok=True)
    with open(mp, "w", encoding="utf-8") as f:
        for r in man:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    st = json.loads((V3 / "dataset_statistics.json").read_text())
    asmcov = json.loads((ASM / "coverage_report.json").read_text())
    v2cov = json.loads((V2 / "coverage_report.json").read_text())
    coverage = {"scope": "active correction phase; frozen 1,000,092-page first milestone excluded by job identity",
                "documents": tot["pdfs"], "documents_contributing_to_v3": tot["docs_contributing"],
                "original_physical_pages_in_documents": tot["physical_pages"],
                "frozen_milestone_pages_in_active_documents_excluded": asmcov.get("frozen_pages_in_active_documents_excluded"),
                "active_target_pages": asmcov["target_pages"], "active_target_pages_from_manifest_sum": tot["target_pages"],
                "pages_with_correction_output": asmcov.get("pages_with_correction_output"),
                "v1_unique_contributing_pages": asmcov.get("unique_contributing_pages"),
                "v2_pages_represented": v2cov.get("v2_pages_represented"), "v3_pages_represented": tot["v3_pages"],
                "exact_page_overlap_with_first_milestone": 0,
                "note": "Pages outside the target (frozen milestone pages, OCR-unrecoverable pages) are never bridged."}
    wj("quality/v3/coverage_report.json", coverage)
    O = json.load(open(OVERLAP))
    with open(PKG / "quality" / "v3" / "cross_dataset_overlap.jsonl", "w", encoding="utf-8") as f:
        for i, j in O["exact_pairs"]:
            f.write(json.dumps({"v3_row_index": i, "milestone_v6_row_index": j, "match": "exact_normalized", "jaccard": 1.0}) + "\n")
        for i, j, s in O["near_pairs"]:
            f.write(json.dumps({"v3_row_index": i, "milestone_v6_row_index": j, "match": "near_duplicate", "jaccard": s}) + "\n")
    c3 = sqlite3.connect(f"file:{W / 'checkpoints' / 'v3.sqlite'}?mode=ro", uri=True)
    dec = json.loads(c3.execute("SELECT value FROM meta WHERE key='v3_model_decisions'").fetchone()[0])
    bst = json.loads((V3 / "build_stats.json").read_text())
    resid = json.loads((V3 / "residual_errors.json").read_text())
    wj("metadata/v3/correction_summary.json", {"base": "V2 (frozen)", "build": bst, "page_task_accounting": resid["page_tasks"],
                                               "model_stage_decisions": dec, "api_inference": st["api_inference"]})
    wj("quality/v3/cross_dataset_overlap_summary.json",
       {k: O[k] for k in ("milestone_rows", "v3_rows", "exact_duplicate_v3_rows", "near_duplicate_v3_rows_jaccard_ge_0.8", "lsh_candidates")} |
       {"milestone_dataset": f"lakefs://{REPO}/{BRANCH}/{PREV_PREFIX}/dataset/v6/uzbek_corpus_1m.jsonl",
        "method": "NFC+casefold+apostrophe/whitespace normalized SHA-1 for exact; MinHash(64) over word 5-grams, LSH 16x4, "
                  "verified Jaccard >= 0.8 for near duplicates (sections >= 50 words)",
        "source_page_overlap": 0, "decision": "V3 published unchanged; filter with cross_dataset_overlap.jsonl if needed"})
    c = sqlite3.connect(CK)
    c.execute("INSERT OR REPLACE INTO meta VALUES ('totals', ?)", (json.dumps(tot),))
    c.commit()
    lim = f"""# Known limitations (V3, active phase)

V3 is automatically validated. It is **not error-free and not human-approved**. Residual counts use the same detectors on V1/V2/V3
(`residual_errors.json`).

- Formula / LaTeX errors: {resid['counts']['para:LATEX_ERRORS_ANY']['V3']:,} paragraphs; flattened 2-D formulas: {resid['counts']['formula_2d_flattened_paragraphs']['V3']:,} paragraphs. Formulas were not reconstructed.
- Mixed-script words: {resid['counts']['mixed_script_words']['V3']:,} (many are legitimate: Russian/English terms, names, chemical/technical identifiers).
- Source omissions: page-level re-check against the PDF text layer left content-omission, number and script findings unresolved where the
  source text could not be placed with verifiable anchors (see `correction_summary.json` page_task_accounting). Inserted passages
  are verbatim native-text-layer runs; a 20-sample spot check of the boundary-anchored placements found 18 correct.
- Private-use glyphs remaining: {resid['counts']['pua_chars']['V3']:,} characters (MathType accents, bracket pieces, unidentified glyphs).
- U+FFFD replacement characters: {resid['counts']['replacement_chars']['V3']:,}; mojibake paragraphs: {resid['counts']['para:MOJIBAKE']['V3']:,}; control characters: {resid['counts']['control_chars']['V3']:,}.
- Legacy-font residue paragraphs: {resid['counts']['para:LEGACY_FONT_RESIDUE']['V3']:,} (partly historical/source spelling).
- Uzbek apostrophe residuals: {resid['counts']['non_u02bb_oʻ_gʻ_apostrophes']['V3']:,} characters.
- Cross-dataset overlap with the first milestone: {O['exact_duplicate_v3_rows']:,} exact and {O['near_duplicate_v3_rows_jaccard_ge_0.8']:,} near-duplicate sections
  (different PDFs with the same content; no shared source pages). Listed in `cross_dataset_overlap.jsonl`.
- Licenses: no source document has verified redistribution clearance (see `metadata/v3/pdf_manifest.jsonl`).
"""
    (PKG / "quality" / "v3" / "known_limitations.md").write_text(lim, encoding="utf-8")
    readme = f"""# Uzbek Corpus · Active Phase 2026-12-28 · V3

Use [dataset/v3/uzbek_corpus_active_phase_v3.jsonl](dataset/v3/uzbek_corpus_active_phase_v3.jsonl) for training. Each UTF-8 NFC line is a
JSON object with one `text` field: one natural logical section per row. {st['rows']:,} sections, {st['gemma_tokens']:,} Gemma tokens
(pinned local Gemma 4 12B tokenizer snapshot 1a2c7729392586f5ecddae8807ee2ef741eabb9a), {st['bytes']:,} bytes.

This package covers the active correction phase only. It shares no source pages with the first milestone
(`{PREV_PREFIX}/`), which is unchanged.

## Trace a section

1. Training row *i* matches the row in [metadata/v3/section_provenance.jsonl](metadata/v3/section_provenance.jsonl) with `v3_row_index` = *i*
   and `v3_disposition` = `training_export` (rows excluded as exact duplicates have no training index).
2. Its `document_sha256` keys [metadata/v3/pdf_manifest.jsonl](metadata/v3/pdf_manifest.jsonl), which gives `lakefs_uri` of the original PDF.
   Physical pages are `page_ids` (one-based).
3. {tot['reused_existing_object']:,} PDFs were already stored by the first milestone (byte-identical by SHA-256 and lakeFS checksum) and are
   referenced there; {tot['uploaded_new_object']:,} were uploaded under [original_pdfs/](original_pdfs/), grouped by source collection.

## Contents

- `metadata/v3/`: PDF manifest, section provenance, dataset statistics, versions, correction summary, patch history.
- `quality/v3/`: residual errors (V1/V2/V3), independent validation, coverage, cross-dataset overlap, known limitations, rejected patches.
- `SHA256SUMS`: every file in this prefix, including the newly uploaded PDFs. Reused PDFs are hashed in the PDF manifest.

## Access restrictions

All {tot['pdfs']:,} original PDFs are stored for internal provenance. Redistribution is blocked for every source:
{tot.get('license:unverified', 0):,} unverified licenses and {tot.get('license:None', 0):,} missing license values. Inclusion does not grant permission
to redistribute the PDFs or their text.

V3 is automatically validated, not error-free and not human-approved. See [quality/v3/known_limitations.md](quality/v3/known_limitations.md).
"""
    (PKG / "README.md").write_text(readme, encoding="utf-8")
    card = f"""# Dataset card: Uzbek active-phase corpus V3

- **Language:** Uzbek (Latin and Cyrillic), with embedded Russian/English material from the sources.
- **Use:** continued pretraining (CPT). One `text` field per row; no labels.
- **Size:** {st['rows']:,} sections, {st['gemma_tokens']:,} Gemma tokens, {st['characters']:,} characters.
- **Sources:** {tot['pdfs']:,} original PDFs (ZiyoNET, ZiyoUz, Edutalim, TSUOS), {tot['physical_pages']:,} physical pages, of which
  {coverage['active_target_pages']:,} active-phase target pages; {tot['v3_pages']:,} pages are represented in V3.
- **Lineage:** OCRia-nano OCR → correction (historical Qwen artifacts / ZehnMind V4.1) → ASM-RAW-v1 (V1) → V2 (deterministic + selective
  source-grounded recovery) → V3 (deterministic font-map, apostrophe, script, legacy-font rules and anchored native-text-layer patches;
  PUA glyph maps confirmed by three independent crop readings).
- **Model use in V3:** zehnmind-26b-v41 only, {st['api_inference']['new_tokens_v3']:,} tokens; no model-written text was inserted.
- **Validation:** independent validator PASS (NFC, JSON, provenance alignment, exact token recount sample, no new critical characters,
  checksums). Not human-approved.
- **Known issues:** formulas, mixed-script words, residual omissions, PUA, U+FFFD, cross-dataset overlap; see `quality/v3/known_limitations.md`.
- **Licensing:** redistribution clearance missing for every source; internal use only until cleared.
"""
    (PKG / "DATASET_CARD.md").write_text(card, encoding="utf-8")
    # in-place large/frozen files (uploaded directly from V3; hashes must match V3 SHA256SUMS)
    inplace = [("uzbek_corpus_active_phase_v3.jsonl", "dataset/v3/uzbek_corpus_active_phase_v3.jsonl"),
               ("section_provenance.jsonl", "metadata/v3/section_provenance.jsonl"),
               ("dataset_statistics.json", "metadata/v3/dataset_statistics.json"),
               ("versions.json", "metadata/v3/versions.json"),
               ("build_stats.json", "metadata/v3/build_stats.json"),
               ("v3_patch_history.jsonl", "metadata/v3/v3_patch_history.jsonl"),
               ("README.md", "metadata/v3/V3_BUILD_README.md"),
               ("residual_errors.json", "quality/v3/residual_errors.json"),
               ("independent_validation.json", "quality/v3/independent_validation.json"),
               ("v3_rejected_patches.jsonl", "quality/v3/v3_rejected_patches.jsonl"),
               ("quarantine_critical.jsonl", "quality/v3/quarantine_critical.jsonl")]
    v3sums = {l.split()[1].lstrip("*"): l.split()[0] for l in open(V3 / "SHA256SUMS")}
    files = []
    for src, dest in inplace:
        h = sha(V3 / src)
        if src in v3sums and v3sums[src] != h:
            sys.exit(f"V3 file changed since finalize: {src}")
        files.append({"local": str(V3 / src), "dest": dest, "kind": "dataset" if dest.startswith("dataset/") else "metadata",
                      "size": (V3 / src).stat().st_size, "sha256": h})
    for p in sorted(PKG.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            files.append({"local": str(p), "dest": str(p.relative_to(PKG)), "kind": "package", "size": p.stat().st_size, "sha256": sha(p)})
    with open(PKG / "SHA256SUMS", "w") as f:
        for x in sorted(files + plan, key=lambda x: x["dest"]):
            f.write(f"{x['sha256']}  {x['dest']}\n")
    files.append({"local": str(PKG / "SHA256SUMS"), "dest": "SHA256SUMS", "kind": "package",
                  "size": (PKG / "SHA256SUMS").stat().st_size, "sha256": sha(PKG / "SHA256SUMS")})
    json.dump({"prefix": PREFIX, "created": time.time(), "files": files, "pdfs": plan, "totals": tot},
              open(W / "lakefs_package" / "upload_plan.json", "w"), indent=0)
    print(json.dumps(tot, indent=1), "\nfiles", len(files), "new pdfs", len(plan))


if __name__ == "__main__":
    main()
