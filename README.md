# Uzbek Pretraining Corpus — OCR & ZehnMind-26B V4.1 Production Pipeline

Production pipeline for converting 13,413 unique Uzbek PDFs (2,111,344 OCR pages across `Edutalim`, `TSUOS`, `ZiyoNET`, and `ZiyoUz`) into a high-fidelity Continued Pretraining (CPT) corpus. The frozen milestone delivers one UTF-8 NFC JSONL file with one natural logical section per row.

> **STRICT MODEL POLICY (ACTIVE):** All active inference pathways are fail-closed locked to **`zehnmind-26b-v41`** via [model_guard.py](src/uzbek_corpus/model_guard.py) (`GuardedSession`, `validate_model`, `validate_outgoing_payload`). `qwen4-35b`, all other Qwen models, `zehnmind-26b-v4`, `zehnmind-26b`, and automatic fallbacks are **strictly blocked before network transmission**. All `725,849` historically corrected Qwen pages and `274,208` quality-audited pages remain preserved intact without checkpoint reset.

---

## 1. Repository Structure

```text
OCRia-nano-1.5-OCR/
├── pyproject.toml                   # Package metadata, dependencies, CLI entrypoints
├── .env                             # API credentials & endpoint (gitignored)
├── .gitignore
├── README.md
├── config/
│   ├── prompts/ocr_correction_v7.txt
│   └── schemas/ocr_response_v1.json
├── src/uzbek_corpus/
│   ├── config.py                    # Single source of paths, env, prompt, schema, ZehnMind V4.1 allowlist
│   ├── model_guard.py               # Centralized fail-closed model guard (zehnmind-26b-v41 ONLY, GuardedSession)
│   ├── db.py                        # SQLite WAL/RO helpers & exclusive file lock
│   ├── storage.py                   # Atomic JSON writes & thread-safe OCR LRU cache (64)
│   ├── qwen_client.py               # Pooled GuardedSession client, health check, error classification, splitting
│   ├── validators/
│   │   ├── block_classifier.py      # 18-class structural block classifier & hierarchical section boundary detector
│   │   ├── quality_gate.py          # Unified validate_output + improved page-level evaluate_page_quality
│   │   ├── content_classifier.py    # Script/content classifier, Arabic/RTL, Uzbek Cyrillic vs Russian, 40:27 refs & 2-up pages
│   │   ├── layout_preprocessor.py   # Deterministic page-number & watermark stripper
│   │   ├── layout_analyzer.py       # V2 line-grouped gutter layout, column reconstruction, missed-table & crop bbox
│   │   ├── table_validator.py       # Markdown + source-comparative table, header-split, misplaced-column & merged-cell validator
│   │   ├── text_normalizer.py       # NFC, Symbol-font PUA decoder, recursive-descent LaTeX AST, Uzbek apostrophes, hyphen repair
│   │   └── recovery_router.py       # Evidence-based 7-category page recovery routing
│   └── pipeline/
│       ├── ocr_recovery.py          # Failed OCR chunk/page recovery
│       ├── manifest.py              # OCR manifest validation & export
│       ├── init_checkpoint.py       # SQLite 4-page checkpoint initializer
│       ├── job_builder.py           # 4-page / 10k-char production job inventory builder
│       ├── correction_worker.py     # Continuous adaptive C8->C48 ZehnMind V4.1 worker (fail-closed)
│       ├── quality_processor.py     # Continuous (--watch) incremental deterministic post-processor & quality_pipeline_v1.sqlite
│       ├── source_quality_recovery.py # Tiered source-aware recovery (Deterministic -> Native PDF -> Draft-Sanitized 300-DPI Vision)
│       ├── recovery_sync.py         # Legacy 8-tier flag triage & recovery queue sync
│       ├── text_recovery.py         # Adaptive thinking text recovery worker
│       ├── source_evidence.py       # Local native-text + PNG evidence worker
│       ├── source_recovery.py       # Source-aware text recovery worker
│       ├── vision_recovery.py       # Multimodal Vision recovery worker (C8, Thinking OFF default, formula crops)
│       ├── column_recovery.py       # Adaptive N-column & dense-page recovery (streaming repetition abort)
│       ├── candidate_selector.py    # Multi-source best candidate selection (acceptance_v3)
│       ├── retry_scheduler.py       # Adaptive retry scheduler
│       ├── orchestrator.py          # Integrated cycle orchestrator
│       ├── monitor.py               # Live CLI + local browser dashboard (--web) with Quality, Security & 1M Milestone panels
│       ├── milestone_exporter.py    # Automatic 1M-page milestone snapshot, section assembly & single-file JSONL export
│       └── dataset_builder.py       # Cross-page continuity, dedup, section assembly & 4-shard JSONL export
├── scripts/                         # Thin CLI wrappers
│   ├── run_worker.py
│   ├── run_quality_pipeline.py
│   ├── run_column_recovery.py
│   ├── run_monitor.py
│   ├── run_milestone_export.py      # Automatic 1M-page milestone watcher (--watch) & manual/pilot exporter
│   ├── run_orchestrator.py
│   ├── sync_recovery.py
│   └── build_dataset.py
├── tests/                           # Offline unit tests (no live API calls)
│   ├── test_quality_fixes_v3.py     # Offline regression tests for Cases A-E (Symbol PUA, LaTeX AST, tables, 18-class headings)
│   ├── test_milestone_exporter.py   # Offline milestone snapshot, hierarchy, boundary deferral & JSONL integrity tests
│   ├── test_model_guard.py          # Mocked-transport fail-closed ZehnMind V4.1 security tests
│   ├── test_validators.py
│   └── test_pipeline_imports.py
├── notebooks/
│   └── ocr_pipeline.ipynb
└── archive/                         # Historical benchmarks, pilots, audits, legacy workers & prompts
```

---

## 2. Performance Optimization & Observed Results (2026-12-17)

### Problem & Confirmed Root Causes
1. **Client-side fixed batch barrier (fixed):** The original worker submitted 48 jobs and waited for all 48 to finish before starting the next batch. Over 240 jobs before restart, effective concurrency averaged **23.98 / 48 (50.0%)** with straggler gaps up to **106s** (live snapshots dipping to **3 / 48** active requests). Local preprocessing/layout overhead measured only **1.57 ms/job**.
2. **Remote vLLM server load variability (server-side):** Per-request generation speed varied between **48–54 tok/s** (afternoon shared load) and **93–103 tok/s** (low-load periods).
3. **API outage retry exhaustion (fixed):** Transient/outage HTTP errors (`404/502/503/504/429`) previously burned document retry budgets (`19` of `23` failed jobs were `HTTP_404` casualties).

### Implemented Improvements
- **Continuous in-flight scheduler** (`FIRST_COMPLETED`) in [correction_worker.py](src/uzbek_corpus/pipeline/correction_worker.py) keeping `48/48` slots continuously utilized, with bounded adaptive concurrency (`[16, 24, 32, 48]`), outage-safe retry classification, `/v1/models` health probing, `Retry-After` handling, depth-2 bounded splitting, thread-safe OCR caching (`maxsize=64`), connection pooling, crash-safe resume, graceful signal draining, and live telemetry (`live_worker_stats.json`).
- **Live CLI + Web Monitor** in [monitor.py](src/uzbek_corpus/pipeline/monitor.py) showing 30s/1m/5m/15m/session throughput, tokens/sec, latency `Avg/P50/P95/P99`, HTTP error counts, stall detection, storage projections, and stage-separated progress.
- **Deterministic Quality & Section Assembly** in [text_normalizer.py](src/uzbek_corpus/validators/text_normalizer.py), [recovery_sync.py](src/uzbek_corpus/pipeline/recovery_sync.py), and [dataset_builder.py](src/uzbek_corpus/pipeline/dataset_builder.py).

### Measured Improvement

| Metric | Before (Fixed Batch Barrier) | After (Continuous Scheduler) |
|---|---:|---:|
| Active concurrency slots | `23.98 / 48` (50%, dips to 3/48) | **`48 / 48` (100%, 0 idle)** |
| Pre-restart baseline → Post-restart (heavy load) | `1.074 pages/s` (`1,369 out_tok/s`) | **`1.736 pages/s` (`1,685 out_tok/s`, +62%)** |
| Sustained throughput (normal load, 18:55) | `~3.1 pages/s` (`~2,666 out_tok/s`) | **`3.823 pages/s` (`3,194 out_tok/s`)** |
| Outage failed jobs (`HTTP_404`) | `19` exhausted | **`19` recovered cleanly; `0` new API errors** |

**Final Dataset Pilot Preview** (`25` books / `4,036` pages in `9.1s`): `2,754` logical sections across 4 balanced shards (`689 / 689 / 688 / 688`, max diff `1`), `1,012` cross-page merges, `35` watermarks & `56` repeated running headers removed, `52` malformed table/LaTeX sections quarantined.

---

## 3. Quality Gate & Recovery Pipeline Optimization (2026-12-18)

### Actual Backlog Audit (Read-Only Across 65,846 Jobs / 229,681 Pages)
While the C48 correction worker ran cleanly (`>228k` pages corrected, `4.0–4.7 pages/s`), `99.87%` of jobs were flagged `needs_recovery` at the job level. A full read-only page-level audit (`reports/backlog_audit_snapshot.json`) revealed six primary false-positive drivers alongside real corruption:

1. **`LAYOUT_ARTIFACT_VERIFICATION` (`177,772` pages / `77.4%`):** Emitted on every already-verified watermark (`www.ziyouz.com kutubxonasi`) and margin page number stripped by `layout_preprocessor.py`, poisoning 4-page jobs into `needs_recovery`.
2. **`READING_ORDER_REVIEW` (`80,923` pages / `35.2%`):** `layout_analyzer.py` V1 classified word-level `text_items` on the same horizontal line as left/right columns, causing a **~90% false-positive `MIXED_LAYOUT` rate** on single-column prose plus `UNKNOWN` on short pages.
3. **`NUMBER_REVIEW` (`121,488` pages / `52.9%`):** Raw `re.findall(r"\d+", raw) != re.findall(r"\d+", restored)` triggered on Qwen-stripped edge page numbers, thousands spaces (`1 000` vs `1000`), math superscripts (`b²` vs `$b^{2}$`), and table reordering (`48.8%` false positives), while still hiding behind noise that obscured genuine numeric changes (`14`→`1`, `005`→`5`, dropped chart numbers).
4. **`LENGTH_RATIO_REVIEW` (`14,366` pages / `6.3%`):** Raw string-length comparison penalized Qwen for collapsing LiteParse's horizontal ASCII space-padding (`76.8%` false positives when measured after whitespace normalization and artifact accounting).
5. **`NEEDS_IMAGE_REVIEW::TABLE_VERIF` (`16,360+` pages):** `table_validator.py` unconditionally flagged every `table` block even when Markdown syntax and source numbers/units agreed.
6. **Job-level vs page-level inflation & model-emitted minor typos:** `2,831+` completely unflagged pages were trapped inside `needs_recovery` jobs, and `INCOMPLETE`/`NEEDS_CONTEXT` frequently flagged normal cross-page sentence continuations or short non-numeric typos already corrected by Qwen.

### Implemented Deterministic Post-Processing & Validators
Original PDFs, OCR JSONs, and Qwen `result.json` files remain **strictly immutable**. All post-processed candidates and audit trails are written separately to `/mnt/external_ssd/OCR_llama_index/processed/quality_candidates_v1/` and `/mnt/external_ssd/OCR_llama_index/checkpoints/quality_pipeline_v1.sqlite` (zero lock contention with the live correction worker):

- **[content_classifier.py](src/uzbek_corpus/validators/content_classifier.py):** Added adaptive document/script/content classification (`prose`, `poetry`, `formula`, `table`, `dictionary`, `arabic_multilingual`, `mixed`), Arabic logical-order & RTL/LTR collision detection (never reversing Arabic strings), contextual Uzbek Cyrillic (`қ/ҳ/ғ/ў`) corruption detection that exempts legitimate Russian passages, dictionary numerical-reference validation (`40:27`, `113:1`, `114:1`), and 2-up scanned book page-number verification (`428/429`, `468/469`).
- **[text_normalizer.py](src/uzbek_corpus/validators/text_normalizer.py):** Added artifact-aware `compare_numbers` (supports Arabic-Indic digits `۸۲۸`↔`828` and 2-up printed page numbers while strictly preserving leading zeros `005`≠`5` and exponents `x^2`≠`x^3`), whitespace/artifact-aware `compute_length_ratio`, strengthened `validate_latex_formulas` (`\left`/`\right`, incomplete `\frac`, invalid escapes, prose inside math), and non-mutating `postprocess_page_blocks` with full transformation logging.
- **[layout_analyzer.py](src/uzbek_corpus/validators/layout_analyzer.py):** Upgraded to V2 line-grouped vertical-gutter detection (`SINGLE_COLUMN`, `SINGLE_COLUMN_SHORT`, `MULTI_COLUMN`, `POETRY_MULTI_COLUMN`, `MIXED_LAYOUT`), deterministic two-column reading-order reconstruction (`reconstruct_column_reading_order`), probable missed-table detection (`detect_probable_ocr_table`), and targeted formula bounding-box locator (`locate_region_bbox`).
- **[table_validator.py](src/uzbek_corpus/validators/table_validator.py):** Added source-comparative `validate_table_against_source` (merged-cell sparsity, alignment anomalies, leading-zero codes, units/symbols, continuation headers) plus structured internal merged-cell representation (`extract_table_structure`, `render_structured_table_markdown`). Verified to catch both known real table errors (`ziyonet_107812.pdf` p.13 with `TABLE_MERGED_CELL_REVIEW` + formula crop bbox, and `ziyouz_5990.pdf` p.27).
- **[quality_gate.py](src/uzbek_corpus/validators/quality_gate.py) & [recovery_router.py](src/uzbek_corpus/validators/recovery_router.py):** Implemented page-level `evaluate_page_quality` and 7-category routing (`CLEAN_CANDIDATE`, `DETERMINISTIC_FIX`, `CROSS_PAGE_RECONCILIATION`, `TEXT_RECOVERY`, `VISION_RECOVERY`, `SOURCE_VERIFICATION`, `QUARANTINE`).
- **[quality_processor.py](src/uzbek_corpus/pipeline/quality_processor.py):** Resumable document-grouped multi-process incremental quality triage worker (`1,116 pages/s` on 10 CPU workers, 0 API calls) with cross-page boundary reconciliation and fast pre-aggregated summary tables.
- **[vision_recovery.py](src/uzbek_corpus/pipeline/vision_recovery.py) & [candidate_selector.py](src/uzbek_corpus/pipeline/candidate_selector.py):** Added targeted 300-DPI formula-region PDF cropping (`VISION_THINKING_DEFAULT=False`, `MAX_ATTEMPTS=2`, on-demand rendering without duplicate PNG bloat) and multi-source `acceptance_v3` candidate selection (`TEXT`, `DETERMINISTIC`, `TEXT_RECOVERY`, `SOURCE_AWARE`, `VISION`) using source-fidelity tiering (`source_verified` > `structurally_valid` > `unresolved` > `quarantined`).
- **[monitor.py](src/uzbek_corpus/pipeline/monitor.py):** Extended CLI + live web dashboard (`:8501`) with a dedicated **Quality and Recovery** section displaying exact page-level metrics, routing breakdown, top remaining flags vs cleared false positives, and avoided API tokens.
- **[dataset_builder.py](src/uzbek_corpus/pipeline/dataset_builder.py):** Integrated `quality_pipeline_v1.sqlite` & `acceptance_v3` candidates, exact section deduplication (`content_sha256`), full provenance fields (`candidate_refs`, `source_verified`, `unresolved_issues`), and 4-shard row-balanced export (`max_diff <= 1`).

### Measured Full-Backlog Triage Results (79,112 Jobs / 274,208 Pages, 0 API Calls)

| Metric | Measured Result |
|---|---:|
| Audited pages (`79,112` jobs in `611.46s`, `0` API calls) | **`274,208` pages** |
| Originally flagged pages (`needs_recovery`) | `270,578` (`98.68%`) |
| **Deterministically resolved (`DETERMINISTICALLY_RESOLVED` + `STRUCTURALLY_VALID`)** | **`70,236` pages (`25.6%`)** (incl. `4,998` cross-page reconciled) |
| Adaptive content types | `prose`: `192,624` · `poetry`: `31,210` · `formula`: `22,041` · `table`: `17,508` · `dictionary`: `4,546` · `mixed`: `3,562` · `arabic_multilingual`: `1,098` · `pre_flagged`: `1,619` |
| Granular error-category pages | `mixed_script`: `37,075` · `table`: `18,298` · `formula`: `12,981` · `multi_column`: `12,707` · `cyrillic`: `9,264` · `poetry`: `1,335` · `num_refs`: `1,093` · `rtl_ltr`: `949` · `unicode`: `151` · `arabic_script`: `20` |
| Canonical recovery routing (grouped 1 task/page) | `VISION_RECOVERY_REQUIRED`: `125,069` · `TEXT_RECOVERY_REQUIRED`: `40,535` · `SOURCE_VERIFICATION_REQUIRED`: `32,985` · `QUARANTINED`: `5,383` |
| Cleared false positives (top) | `LAYOUT_ARTIFACT`: `213,494` · `READING_ORDER`: `86,140` · `NUMBER_REVIEW`: `70,120` · `NEEDS_IMAGE_REVIEW`: `25,080` · `NEEDS_CONTEXT`: `22,541` · `TABLE_VERIF`: `13,575` · `LENGTH_RATIO`: `13,454` · `INCOMPLETE`: `8,254` |
| **Estimated API tokens avoided (at ~13% corpus)** | **`145,629,298` tokens** (`82.64M` input + `62.99M` output across `66,855` previously flagged pages) |

**Final-Mode Dataset Builder Pilot (`50` docs using `quality_pipeline_v1.sqlite`):** Loaded `1,751` `structurally_valid` pages (excluded `5,425` unresolved and `122` quarantined pages), assembled `2,190` logical sections (`0` hard errors, `211` cross-page merges, `106` running headers removed, `2` duplicate sections skipped) into 4 balanced shards (`548 / 548 / 547 / 547`).

### Adaptive Multi-Column & Dense-Page Recovery (`ziyouz_2554.pdf` Page 64 Regression)
- **Root Cause Confirmed from Saved Raw Attempts (`attempt_1..3/raw_full.json`):** `reasoning_tokens = 0` on all 3 attempts. Because OCR flattened a dense 3-column Uzbek Cyrillic encyclopedia (`ziyouz_2554.pdf` p.64, native text `27` chars) horizontally line-by-line across columns (`x0` peaks at `0.0565`, `0.3569`, `0.6580`), Qwen4-35B entered **degenerate repetition loops** on every attempt (`attempt_1`: infinite `issues[]` loop; `attempt_2`/`attempt_3`: infinite `blocks[]` loop cycling `АСФАНДИЕРХОН → АСФИКСИЯ → АСФАЛЬТ`), burning `16,384 × 3 = 49,152` output tokens without finishing.
- **Implemented Solution (Independent Downstream Worker, Zero Worker Restart):**
  - Dynamic N-column layout detection (`1–5+` columns + mixed layouts + fused-OCR `x0`-peak detection with optional PDF ink-density gutter refinement) and adaptive segmentation in [layout_analyzer.py](src/uzbek_corpus/validators/layout_analyzer.py) (`detect_column_layout`, `segment_dense_page`).
  - Independent per-segment restoration (`Thinking OFF`, bounded `max_tokens=6144` per segment, SSE streaming repetition detection with immediate HTTP stream abort, automatic targeted column Vision crops when OCR columns are fused, cross-column paragraph continuity merging, full schema/repetition/numeric/Unicode validation) in [column_recovery.py](src/uzbek_corpus/pipeline/column_recovery.py) + [run_column_recovery.py](scripts/run_column_recovery.py), integrated into [candidate_selector.py](src/uzbek_corpus/pipeline/candidate_selector.py) and [dataset_builder.py](src/uzbek_corpus/pipeline/dataset_builder.py).
- **Verified Regression Result (`ziyouz_2554.pdf` p.64):** Detected `THREE_COLUMN` (`gutters=[0.3476, 0.6492]`, `ocr_columns_fused=True`), restored all `3/3` isolated column crops cleanly with **0 repetition loops** in `3,748` total output tokens (`1,256 + 1,279 + 1,213` vs `49,152` wasted previously), preserving alphabetical reading order (`АСТРОНОМИЯ` → `АСТРООРИЕНТАЦИЯ` merged across Col 1→2 → ... → `АСУ` → `АСФАЛЬТ` → `АСФАНДИЁРХОН` → `АСФИКСИЯ` → `АСЦИТ`) and fixing OCR corruptions (`ва 6.` → `ва б.`, missing sentences restored).

### Remaining Limitations & Proposed Next Improvements
- **Native-PDF zero-API verification pass:** Sampling confirmed `~75%` (`30/40`) of corpus PDFs carry native text layers. Running a non-API PyMuPDF verification pass over `SOURCE_VERIFICATION` pages can promote additional pages to `source_verified` before invoking ZehnMind V4.1 Vision recovery.
- **Selective corpus-wide Vision recovery:** Targeted Vision recovery (`source_quality_recovery.py` / `vision_recovery.py --source-db quality`) runs strictly on `zehnmind-26b-v41` within shared API capacity so it does not starve the active correction worker.
- **Handwritten mathematical formulas:** K14 evaluation showed weaker accuracy on irregular handwritten math; uncertain handwriting + formula pages remain routed to targeted verification or quarantine rather than silent acceptance.

---

## 3.5. Production Quality Fixes: Unicode/Symbol-PUA, LaTeX AST, Tables & 18-Class Structure (2026-12-21)

### Confirmed Root Causes from Real Production Regression Cases
1. **Word Equation 3.0 Microsoft `Symbol` Font PUA Corruption (Cases B, C, D — `ziyonet_109021.pdf` p.36, 68, 76–79):** Embedded Microsoft `Symbol` font glyphs (`U+F020..U+F0FF` for Greek/math operators and `U+F0E6..U+F0FE` for tall 2D parentheses) were flattened into 1D ASCII by LiteParse/OCRia. Text-only correction without visual context emitted broken unbraced `\frac 90 + \phi`, `\frac \right`, repeated `\frac{P}{P2}`, `E o6`, `mu o`, and `;n`/`.n` artifacts.
2. **Broken Markdown Tables on Bordered/Merged Educational Grids (Case A — `ziyonet_147514.pdf` p.279–280):** Vertically merged cells and embedded images caused text-only correction to shift instructions into the empty `Izoh` column and collapse headers (`Topshiriqni Izoh`) into 2–3 columns.
3. **False Heading Classification (Case E — `ziyonet_109021.pdf` p.76–79):** Figure captions (`11.6-rasm 11.7-rasm`, `11.8-rasm. ...`, `11.9-rasm. ...`) and prose lead-in sentences were tagged `heading`, risking spurious CPT JSONL section splits.
4. **K14 Integration Audit:** Verified honestly that `correction_worker.py` executes text-only 4-page correction on existing LiteParse OCR artifacts; full Unicode/LaTeX-AST/Table/18-class validation and Draft-Sanitized 300-DPI Vision recovery are now integrated into `quality_processor.py --watch`, `source_quality_recovery.py`, `dataset_builder.py`, and `milestone_exporter.py` without interrupting live production.

### Implemented Production Fixes
- **[text_normalizer.py](src/uzbek_corpus/validators/text_normalizer.py):** Added `SYMBOL_FONT_PUA_MAP` (`U+F020..U+F0FF`), `SYMBOL_TALL_DELIM_PUA` (`U+F0E6..U+F0FE`), `inspect_unicode_encoding()`, safe inline `decode_symbol_font_pua_simple()`, recursive-descent LaTeX tokenizer & AST validator (`_tokenize_latex_math`, `_validate_latex_ast`), deterministic delimiter/separator repair (`repair_latex_delimiters_and_syntax`), expanded Uzbek `Oʻ`/`Gʻ`/`ʼ` apostrophe normalization (including backticks `` ` `` and word-final `tog\``), and hyphenated linebreak repair (`Timu-\nrid` → `Timurid`).
- **[block_classifier.py](src/uzbek_corpus/validators/block_classifier.py):** Implemented 18-class structural block classification (`DOCUMENT_TITLE`, `CHAPTER_HEADING`, `SECTION_HEADING`, `SUBSECTION_HEADING`, `APPENDIX_HEADING`, `FIGURE_CAPTION`, `TABLE_CAPTION`, etc.) enforcing `SECTION_BOUNDARY_CLASSES` in `dataset_builder.py` and `milestone_exporter.py`.
- **[table_validator.py](src/uzbek_corpus/validators/table_validator.py):** Added `TABLE_HEADER_SPLIT_ERROR` and `TABLE_MISPLACED_CELL_COLUMN` detectors.
- **[source_quality_recovery.py](src/uzbek_corpus/pipeline/source_quality_recovery.py):** Implemented tiered source-aware recovery (`Deterministic → Native PDF → Draft-Sanitized 300-DPI Vision` strictly via `GuardedSession` locked to `zehnmind-26b-v41`, zero Qwen, zero ZehnMind V4).
- **[quality_processor.py](src/uzbek_corpus/pipeline/quality_processor.py) & [monitor.py](src/uzbek_corpus/pipeline/monitor.py):** Added `--watch` continuous incremental quality auditing (read-only on main DB, 0 API calls, preserving `source_verified` recoveries) and the live **Adaptive Quality & Recovery Panel** on `http://127.0.0.1:8501` (forwarded `:8502`).

---

## 4. Operational Commands

Activate environment first (`uzbek-corpus` is installed editable):
```bash
conda activate paddleocr_benchmark
cd /home/intern/OCRia-nano-1.5-OCR
```

### Live Monitoring (Terminal & Browser)
```bash
# Terminal dashboard:
python -u scripts/run_monitor.py
# One-shot snapshot:
python -u scripts/run_monitor.py --once
# Local browser dashboard (running on port 8501):
python -u scripts/run_monitor.py --web --host 127.0.0.1 --port 8501
# SSH port forward from laptop (if not using VS Code automatic forwarding):
ssh -L 8501:127.0.0.1:8501 intern@<dgx-host>
# Open http://localhost:8501
```

### Incremental Quality Post-Processing & Triage (Safe While Correction Runs!)
```bash
# Continuous incremental watch mode (read-only on main DB, 0 API calls, feeds live dashboard):
python -u scripts/run_quality_pipeline.py --watch --workers 4 --batch-size 500 --poll-interval 60

# One-shot pass over all newly corrected jobs:
python -u scripts/run_quality_pipeline.py --limit 0 --workers 8 --batch-size 1000
```

### Production Correction Worker (Single Instance Only)
```bash
python -u scripts/run_worker.py --limit 0
# Optional: recover API-outage failed jobs on startup after health check:
python -u scripts/run_worker.py --limit 0 --recover-outage-failed
```

### Selective Recovery & Candidate Selection
```bash
# Adaptive N-column / dense-page recovery for failed or DYNAMIC_SPLIT_REQUIRED pages (safe while worker runs):
python -u scripts/run_column_recovery.py --target failed --limit 8
python -u scripts/run_column_recovery.py --target dynamic-split --limit 8 --dry-run
# Vision recovery from quality_pipeline_v1.sqlite (Thinking OFF default, targeted formula crops):
python -u -m uzbek_corpus.pipeline.vision_recovery --source-db quality --limit 16
# Multi-source best candidate selection (acceptance_v3):
python -u -m uzbek_corpus.pipeline.candidate_selector
# Legacy read-only triage check:
python -u scripts/sync_recovery.py --dry-run --limit 500
```

### Automatic 1,000,000-Page Milestone Dataset Export
```bash
# Arm persistent read-only milestone watcher (triggers automatically once unique corrected pages >= 1,000,000):
python -u scripts/run_milestone_export.py --watch --poll-interval 30

# Check current milestone progress without modifying state:
python -u scripts/run_milestone_export.py

# Isolated pilot export verification (zero API calls, never touches milestone_1m/):
python -u scripts/run_milestone_export.py --run-now --force --max-docs 10 --output-dir /tmp/milestone_pilot
```
Milestone deliverables are written atomically to `/mnt/external_ssd/OCR_llama_index/final_dataset/milestone_1m/` (`uzbek_corpus_1m.jsonl`, `provenance_manifest.jsonl`, `dataset_statistics.json`, `quality_report.json`, `integrity_report.json`, `deferred_sections.jsonl`, `quarantine_manifest.jsonl`, `export_checkpoint.sqlite`, `SHA256SUMS`) using **ONE NATURAL LOGICAL SECTION = ONE JSONL ROW** (`{"text":"..."}`, UTF-8 NFC) without stopping active ZehnMind V4.1 correction.

### Final Dataset Construction (Read-Only Against Checkpoints)
```bash
# Pilot verification (uses quality_pipeline_v1.sqlite structurally_valid/source_verified pages):
python -u scripts/build_dataset.py --mode final --max-docs 50 \
  --output-dir /mnt/external_ssd/OCR_llama_index/reports/dataset_v2_pilot_preview

# Final 4-shard production export (after correction + recovery complete):
python -u scripts/build_dataset.py --mode final \
  --output-dir /mnt/external_ssd/OCR_llama_index/final_dataset \
  --tokenizer <target-tokenizer-name-or-path>
```

### Offline Unit Tests
```bash
python -m unittest discover -s tests -v
```

---

## 5. Server-Side Information to Request (If Targeting 5–8+ pages/sec)

Client-side slot utilization is now 100% (`48/48`). Reaching 5–8 pages/sec (~4,700–7,500 output tok/s at ~940 tok/page) depends on remote vLLM capacity. Request from the server administrator:
- **vLLM config:** `max_model_len`, `max_num_seqs`, `max_num_batched_tokens`, `gpu_memory_utilization`, `tensor_parallel_size`, `enable_prefix_caching`, `enforce_eager`, `speculative_config`.
- **Live metrics:** GPU/KV-cache utilization, `num_requests_running`, `num_requests_waiting`, `num_preemptions`, `generation_tokens_per_second`, TTFT, ITL, and shared GPU workloads.

---

## 6. Rollback Instructions

Pre-optimization backups remain preserved in `/mnt/external_ssd/OCR_llama_index/backups/`. To roll back to the legacy standalone script:
```bash
kill -TERM $(lsof -t /mnt/external_ssd/OCR_llama_index/checkpoints/qwen_production.lock)
cp /mnt/external_ssd/OCR_llama_index/backups/qwen_production_worker_v4.py.bak ./qwen_production_worker_v4.py
python -u qwen_production_worker_v4.py --limit 0
```
