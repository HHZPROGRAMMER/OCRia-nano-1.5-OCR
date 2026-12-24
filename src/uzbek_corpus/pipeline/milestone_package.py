"""Prepare the metadata accompanying a verified, unpublished milestone stage."""

import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from uzbek_corpus.pipeline.dataset_versioning import REGISTRY_DB
from uzbek_corpus.pipeline.milestone_reconcile import NORMALIZATION_REVISION
from uzbek_corpus.storage import atomic_json
from uzbek_corpus.validators.text_normalizer import normalize_uzbek_apostrophes

SOURCE_ROOT = Path("/mnt/external_ssd/Uzbek_Pretraining_Corpus")
COMPANION_NAMES = ("pdf_manifest.jsonl", "snapshot_manifest.jsonl", "model_lineage.jsonl",
                   "processing_versions.json", "normalization_report.json", "README.md", "DATASET_CARD.md", "CHANGELOG.md")


def _catalog_by_digest():
    paths = (
        "Edutalim/logs/download_results.jsonl", "TSUOS/pilot_results.jsonl",
        "ZiyoNET/logs/download_results.jsonl", "ZiyoUz/metadata/downloaded_books.jsonl",
        "ZiyoUz/logs/download_results.jsonl",
    )
    catalog = {}
    for name in paths:
        path = SOURCE_ROOT / "Books" / name
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                source = json.loads(line)
                if not source.get("sha256"):
                    continue
                row = catalog.setdefault((name.split("/", 1)[0], source["sha256"]), {})
                values = {
                    "source_url": source.get("source_url") or source.get("url") or source.get("download_url"),
                    "download_url": source.get("download_url"),
                    "title": source.get("title") or source.get("source_title"),
                    "license": source.get("license"),
                }
                for key, item in values.items():
                    if item is not None and not row.get(key):
                        row[key] = item
                row.setdefault("catalog_source", str(Path("Books") / name))
    return catalog


def _baseline_apostrophe_audit(path):
    totals = Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            text = json.loads(line)["text"]
            audit = Counter()
            normalized = normalize_uzbek_apostrophes(text, audit=audit)
            totals["rows_scanned"] += 1
            totals["rows_requiring_normalization"] += normalized != text
            totals["apostrophe_corrections"] += audit["apostrophe_corrections"]
            totals.update({key: count for key, count in audit.items() if key.startswith("variant_")})
    return dict(totals)


def prepare_package(stage):
    from uzbek_corpus.pipeline.milestone_exporter import _sha256_file, get_state

    report = json.loads((stage / "staging_report.json").read_text())
    normalized = json.loads((stage / "normalization_report.json").read_text())
    if not report["integrity"]["passed"]:
        raise ValueError("A passing staging integrity report is required")
    catalog = _catalog_by_digest()
    counts = Counter()
    with closing(sqlite3.connect((stage / "export_checkpoint.sqlite").resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        state = get_state(conn)
        conn.row_factory = sqlite3.Row
        conn.execute("ATTACH DATABASE ? AS frozen", (Path(state["frozen_from"]).resolve().as_uri() + "?mode=ro",))
        with (stage / "pdf_manifest.jsonl").open("w", encoding="utf-8") as stream:
            for row in conn.execute("""SELECT document_sha256, source, pdf_path, snapshot_doc_pages,
                total_doc_pages, doc_complete_in_snapshot FROM snapshot_docs ORDER BY document_sha256"""):
                item = dict(row)
                path = Path(item["pdf_path"])
                lookup = catalog.get((item["source"], item["document_sha256"]), {})
                for key in ("source_url", "download_url", "title", "license", "catalog_source"):
                    item[key] = lookup.get(key)
                counts["pdf_documents"] += 1
                counts["pdf_present"] += path.is_file()
                counts["pdf_with_source_url"] += bool(item["source_url"])
                counts["pdf_with_license_catalog_value"] += bool(item["license"])
                counts["pdf_with_non_unknown_license_claim"] += (
                    str(item["license"] or "").casefold() not in {"", "unverified", "unknown", "none"}
                )
                item["pdf_path"] = str(path.relative_to(SOURCE_ROOT)) if path.is_relative_to(SOURCE_ROOT) else str(path)
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        if counts["pdf_documents"] != int(state["snapshot_documents"]):
            raise ValueError("PDF manifest does not match frozen document count")
        with (stage / "snapshot_manifest.jsonl").open("w", encoding="utf-8") as stream:
            for row in conn.execute("""SELECT p.document_sha256, p.page AS physical_page, p.job_id,
                p.correction_status AS frozen_correction_status, ep.coverage_status AS staged_coverage
                FROM frozen.snapshot_pages p JOIN snapshot_docs d USING(document_sha256)
                LEFT JOIN exported_pages_registry ep USING(document_sha256, page)
                ORDER BY p.document_sha256, p.page"""):
                counts["snapshot_manifest_pages"] += 1
                stream.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
        if counts["snapshot_manifest_pages"] != int(state["snapshot_corrected_pages"]):
            raise ValueError("Snapshot manifest does not match frozen page count")

    with ((stage / "provenance_manifest.jsonl.tmp").open(encoding="utf-8") as records,
          (stage / "model_lineage.jsonl").open("w", encoding="utf-8") as stream):
        for line in records:
            row = json.loads(line)
            if sorted(page["page"] for page in row["page_lineage"]) != row["page_ids"]:
                raise ValueError(f"Missing page lineage for section {row['row_id']}")
            stream.write(json.dumps({key: row[key] for key in (
                "row_id", "document_sha256", "text_sha256", "inference_models", "primary_models",
                "recovery_methods", "page_lineage", "quality_status",
            )}, ensure_ascii=False) + "\n")
            counts["model_lineage_rows"] += 1
            counts["normalized_rows_with_previous_hash"] += bool(row.get("previous_text_sha256"))
    if counts["model_lineage_rows"] != report["TOTAL_JSONL_ROWS"]:
        raise ValueError("Model lineage does not match the checked row count")
    normalized.setdefault("remaining_inconsistent_uzbek_apostrophes", normalized.get("apostrophe_corrections", 0))
    normalized.setdefault("unresolved_critical_unicode_rows", 0)
    normalized.setdefault("approved_ambiguous_cases", normalized.get("ambiguous_uzbek_apostrophes", 0))
    normalized["normalized_rows_with_previous_hash"] = counts["normalized_rows_with_previous_hash"]
    baseline = stage.parent / "sec-v1.1-staging" / "uzbek_corpus_1m.jsonl.tmp"
    if baseline.is_file() and not normalized.get("historical_stage_audit"):
        normalized["historical_stage_audit"] = _baseline_apostrophe_audit(baseline)
    atomic_json(stage / "normalization_report.json", normalized)
    with closing(sqlite3.connect(REGISTRY_DB.resolve().as_uri() + "?mode=ro", uri=True)) as registry:
        registry.row_factory = sqlite3.Row
        versions = []
        for row in registry.execute("SELECT * FROM processing_versions ORDER BY version_id"):
            item = dict(row)
            item["metadata"] = json.loads(item.pop("metadata_json"))
            versions.append(item)
    if NORMALIZATION_REVISION not in {row["version_id"] for row in versions}:
        raise ValueError("The Unicode normalization processing revision is missing")
    atomic_json(stage / "processing_versions.json", {"versions": versions})
    atomic_json(stage / "dataset_statistics.json", {**report, **counts, "status": "AWAITING_SOURCE_VALIDATION"})

    project = Path(__file__).resolve().parents[3]
    (stage / "README.md").write_text(
        "# Uzbek Pretraining Corpus\n\n"
        "The CPT-v1.0.0 training stream uses a single UTF-8 NFC JSONL file. Each decoded text field contains one natural source section.\n\n"
        "Join section provenance and model lineage by row ID. Join the PDF and snapshot manifests "
        "by document SHA-256 and physical page. See the dataset card, normalization report, and exclusions.\n",
        encoding="utf-8",
    )
    (stage / "DATASET_CARD.md").write_text((project / "DATASET_CARD.md").read_text(encoding="utf-8") + (
        f"\n## Staging coverage\n\n"
        f"{report['TOTAL_JSONL_ROWS']:,} sections and {report['TOTAL_TRAINING_TOKENS']:,} training tokens. "
        f"{report['FULLY_EXPORTED_PAGES']:,} fully staged and {report['PARTIALLY_EXPORTED_PAGES']:,} "
        f"partially staged pages out of {counts['snapshot_manifest_pages']:,} frozen pages. "
        f"The PDF manifest records {counts['pdf_with_source_url']:,} source URLs for "
        f"{counts['pdf_documents']:,} PDFs.\n"
    ), encoding="utf-8")
    (stage / "CHANGELOG.md").write_text(
        "# Changelog\n\n## CPT-v1.0.0 candidate\n\n"
        "Targeted section reassembly and incremental recovery reconciliation. "
        "Added Unicode normalization revision UNORM-v1.1 and bound the paired stream hashes to the audit.\n",
        encoding="utf-8",
    )
    atomic_json(stage / "quality_report.json", {
        "status": "AWAITING_SOURCE_VALIDATION", "integrity": report["integrity"],
        "quality_review_completed": False, "redistribution_authorized": False, "manifest_coverage": dict(counts),
    })
    training = "uzbek_corpus_1m.jsonl.tmp"
    paths = (*COMPANION_NAMES, "dataset_statistics.json", "quality_report.json", training,
             "provenance_manifest.jsonl.tmp", "deferred_sections.jsonl.tmp", "quarantine_manifest.jsonl.tmp",
             "foreign_sections.jsonl.tmp")
    manifest = {
        "intended_release_id": "CPT-v1.0.0", "status": "AWAITING_SOURCE_VALIDATION",
        "training_rows": report["TOTAL_JSONL_ROWS"], "training_tokens": report["TOTAL_TRAINING_TOKENS"],
        "dataset_sha256": normalized["dataset_sha256"], "provenance_sha256": normalized["provenance_sha256"],
        "artifacts": {name: _sha256_file(stage / name) for name in paths}, "manifest_coverage": dict(counts),
    }
    atomic_json(stage / "release_manifest.json", manifest)
    paths = (*paths, "release_manifest.json")
    (stage / "SHA256SUMS").write_text("".join(
        f"{manifest['artifacts'].get(name) or _sha256_file(stage / name)}  {name}\n" for name in paths
    ), encoding="utf-8")
    return dict(counts)
