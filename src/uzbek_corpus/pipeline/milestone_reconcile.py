"""Build a fresh milestone checkpoint from committed streams and changed documents."""

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from itertools import zip_longest
from pathlib import Path

from uzbek_corpus.storage import atomic_json
from uzbek_corpus.validators.text_normalizer import normalize_uzbek_apostrophes

NORMALIZATION_REVISION = "UNORM-v1.1"
STREAM_NAMES = (
    "uzbek_corpus_1m.jsonl", "provenance_manifest.jsonl", "deferred_sections.jsonl",
    "quarantine_manifest.jsonl", "foreign_sections.jsonl",
)
OFFSET_KEYS = ("tmp_jsonl_bytes", "tmp_prov_bytes", "tmp_def_bytes", "tmp_quar_bytes", "tmp_foreign_bytes")


def recovery_revisions(conn):
    """Read per-document revisions of all verified frozen recovery routes."""
    digests = {}
    for doc, rid, path, updated, quality_path, digest in conn.execute("""
        SELECT r.document_sha256, r.recovery_id, r.output_path, r.updated_at, q.candidate_path, q.content_sha256
        FROM quality.recovery_queue_v2 r
        JOIN snapshot_docs d ON d.document_sha256=r.document_sha256
        JOIN frozen.snapshot_pages f ON f.document_sha256=r.document_sha256 AND f.page=r.page
        LEFT JOIN quality.page_quality q ON q.page_key=(r.job_id || ':' || r.page)
        WHERE r.status='validated' AND r.output_path IS NOT NULL
        ORDER BY r.document_sha256, r.recovery_id
    """):
        if doc not in digests:
            digests[doc] = hashlib.sha256()
        digests[doc].update(json.dumps([rid, path, updated, quality_path, digest]).encode())
    return {doc: h.hexdigest() for doc, h in digests.items()}


def unincorporated_cross_page_revisions(conn):
    """Return deterministic cross-page resolutions newer than their staged document."""
    return dict(conn.execute("""
        SELECT r.document_sha256, MAX(r.updated_at)
        FROM quality.recovery_queue_v2 r
        JOIN snapshot_docs d ON d.document_sha256=r.document_sha256
        JOIN frozen.snapshot_pages f ON f.document_sha256=r.document_sha256 AND f.page=r.page
        WHERE r.status='reconciled_cross_page' AND r.updated_at>=d.updated_at
        GROUP BY r.document_sha256
    """))


def active_generation(anchor: Path) -> Path:
    """Resolve the committed staging directory through the atomic activation record."""
    try:
        record = json.loads((anchor / "active_generation.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return anchor
    name = record["generation"]
    if Path(name).name != name or not name.startswith(anchor.name + "-update-"):
        raise ValueError("Invalid incremental milestone generation name")
    generation = anchor.parent / name
    if not (generation / "normalization_report.json").is_file():
        raise ValueError(f"Activated milestone generation is incomplete: {name}")
    return generation


def pending_revision_documents(conn, state):
    """Find affected docs without inspecting unaffected PDF artifacts."""
    current = recovery_revisions(conn)
    consumed = json.loads(state.get("recovery_revisions_json", "{}"))
    targets = {doc for doc in current.keys() | consumed.keys() if current.get(doc) != consumed.get(doc)}
    targets.update(unincorporated_cross_page_revisions(conn))
    return current, targets


def watch_incremental(anchor: Path, tokenizer_path: str, poll_interval: int):
    from uzbek_corpus.config import MILESTONE_1M_DIR, MIN_FREE_DISK_BYTES, QUALITY_DB
    from uzbek_corpus.db import exclusive_lock
    from uzbek_corpus.pipeline.milestone_exporter import get_state

    expected = MILESTONE_1M_DIR / "sec-v1.1-reconciled"
    if anchor.resolve() != expected.resolve() or not (anchor / "normalization_report.json").is_file():
        raise ValueError("Continuous repair requires the verified production staging anchor")
    with exclusive_lock(anchor / "incremental.lock"):
        while True:
            if (MILESTONE_1M_DIR / "uzbek_corpus_1m.jsonl").exists():
                print("[incremental] Canonical dataset exists; ending incremental staging", flush=True)
                return
            base = active_generation(anchor)
            try:
                with closing(sqlite3.connect((base / "export_checkpoint.sqlite").resolve().as_uri() + "?mode=ro",
                                             uri=True, timeout=15)) as conn:
                    state = get_state(conn)
                    conn.execute("ATTACH DATABASE ? AS quality", (QUALITY_DB.resolve().as_uri() + "?mode=ro",))
                    conn.execute("ATTACH DATABASE ? AS frozen", (Path(state["frozen_from"]).resolve().as_uri() + "?mode=ro",))
                    _, pending = pending_revision_documents(conn, state)
                if pending:
                    stream_bytes = sum((base / (name + ".tmp")).stat().st_size for name in STREAM_NAMES)
                    if shutil.disk_usage(anchor).free < MIN_FREE_DISK_BYTES + 2 * stream_bytes:
                        raise RuntimeError("Insufficient SSD space for the next verified generation")
                    print(f"[incremental] {len(pending)} pending documents after {base.name}", flush=True)
                    output = anchor.with_name(f"{anchor.name}-update-{time.time_ns()}")
                    result = reconcile_generation(base, output, tokenizer_path)
                    with exclusive_lock(anchor / "activation.lock"):
                        activate_generation(anchor, base, output, result)
            except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
                print(f"[incremental] Keeping the verified generation: {type(error).__name__}: {error}", flush=True)
            time.sleep(max(30, poll_interval))


def activate_generation(anchor, base, output, result):
    """Commit both verified streams and their checkpoint by switching one pointer."""
    from uzbek_corpus.config import MILESTONE_1M_DIR

    if active_generation(anchor) != base or (MILESTONE_1M_DIR / "uzbek_corpus_1m.jsonl").exists():
        raise ValueError("The active milestone changed before staging could commit")
    normalization = result["normalization"]
    if not result["integrity"]["passed"]:
        raise ValueError("Cannot activate an unverified milestone generation")
    atomic_json(anchor / "active_generation.json", {
        "generation": output.name, "previous": base.name, "activated_at_epoch": time.time(),
        "dataset_sha256": normalization["dataset_sha256"], "provenance_sha256": normalization["provenance_sha256"],
        "rows": result["TOTAL_JSONL_ROWS"], "training_tokens": result["TOTAL_TRAINING_TOKENS"],
    })
    fd = os.open(anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    print(f"[incremental] Activated {output.name}: documents={result['reassembled_documents']} "
          f"rows={result['TOTAL_JSONL_ROWS']} tokens={result['TOTAL_TRAINING_TOKENS']} "
          f"sha256={normalization['dataset_sha256']}", flush=True)


def audit_normalization(path, checkpoint):
    """Scan the completed training stream and bind the audit to its exact bytes."""
    from uzbek_corpus.pipeline.milestone_exporter import unicode_section_issues

    total = Counter()
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for row in stream:
            h.update(row)
            text = json.loads(row)["text"]
            audit = Counter()
            normalized = normalize_uzbek_apostrophes(text, audit=audit)
            total.update(audit)
            total["rows_scanned"] += 1
            total["rows_requiring_normalization"] += int(normalized != text)
            total["idempotency_failures"] += int(normalize_uzbek_apostrophes(normalized) != normalized)
            total.update(unicode_section_issues(text, audit))
    if any(total[key] for key in ("rows_requiring_normalization", "idempotency_failures",
                                   "CRITICAL_UNICODE", "UNRESOLVED_UZBEK_APOSTROPHE")):
        raise ValueError(f"Staged rows failed the Unicode gate: {dict(total)}")
    return {
        **total, "revision": NORMALIZATION_REVISION, "dataset_sha256": h.hexdigest(),
        "remaining_inconsistent_uzbek_apostrophes": total["apostrophe_corrections"],
        "unresolved_critical_unicode_rows": total["CRITICAL_UNICODE"],
        "approved_ambiguous_cases": total["UNRESOLVED_UZBEK_APOSTROPHE"],
        "updated_training_tokens": int(checkpoint["training_tokens"]),
    }


def reconcile_generation(base: Path, output: Path, tokenizer_path: str):
    """Preserve the input generation and atomically expose a verified successor."""
    from uzbek_corpus.config import QUALITY_DB
    from uzbek_corpus.db import exclusive_lock
    from uzbek_corpus.pipeline.milestone_exporter import (
        LITERAL_NEWLINE_RE, get_state, resolve_local_tokenizer_with_revision, run_milestone_export,
        set_state, unicode_section_issues, _sha256_file,
    )
    from uzbek_corpus.pipeline.milestone_staging import attach_frozen_membership, reconcile_staging, sync_streams

    if base.resolve() == output.resolve() or output.exists():
        raise FileExistsError("Choose a new staging directory")
    if base.parent.resolve() != output.parent.resolve():
        raise ValueError("Stage the successor alongside its predecessor")
    with exclusive_lock(base / "export.lock"), tempfile.TemporaryDirectory(
        prefix=".milestone-reconciliation-", dir=output.parent,
    ) as temporary, ExitStack() as reads:
        working = Path(temporary) / "generation"
        working.mkdir()
        old_paths = [base / (name + ".tmp") for name in STREAM_NAMES]
        new_paths = [working / (name + ".tmp") for name in STREAM_NAMES]
        source = reads.enter_context(closing(sqlite3.connect(
            (base / "export_checkpoint.sqlite").resolve().as_uri() + "?mode=ro", uri=True,
        )))
        state = get_state(source)
        if state["export_status"] == "COMPLETED" or state["docs_completed"] != state["snapshot_documents"]:
            raise ValueError("Reconciliation requires completed assembly of an unpublished generation")
        for key, path in zip(OFFSET_KEYS, old_paths, strict=True):
            if path.stat().st_size != int(state[key]):
                raise ValueError(f"Base stream size disagrees with checkpoint: {path.name}")
        frozen = Path(state["frozen_from"])
        attach_frozen_membership(source, frozen)
        pairs = reconcile_staging(source, *old_paths[:2], strict=True)
        if pairs["checkpoint_tokens"] != int(state["training_tokens"]):
            raise ValueError("Base stage token totals disagree")
        source.execute("ATTACH DATABASE ? AS quality", (QUALITY_DB.resolve().as_uri() + "?mode=ro",))
        source.execute("BEGIN")
        read_at = source.execute("SELECT CURRENT_TIMESTAMP").fetchone()[0]
        revisions, targets = pending_revision_documents(source, state)
        trusted_base = False
        if (base / "normalization_report.json").is_file() and (base / "staging_report.json").is_file():
            prior_audit = json.loads((base / "normalization_report.json").read_text(encoding="utf-8"))
            prior_report = json.loads((base / "staging_report.json").read_text(encoding="utf-8"))
            trusted_base = (
                prior_report["integrity"]["passed"]
                and prior_audit["revision"] == NORMALIZATION_REVISION
                and prior_audit["rows_scanned"] == pairs["checkpoint_rows"]
                and prior_audit["dataset_sha256"] == _sha256_file(old_paths[0])
                and prior_audit["provenance_sha256"] == _sha256_file(old_paths[1])
            )
        if not trusted_base:
            with old_paths[0].open(encoding="utf-8") as texts, old_paths[1].open(encoding="utf-8") as provs:
                for line, manifest in zip(texts, provs, strict=True):
                    if LITERAL_NEWLINE_RE.search(json.loads(line)["text"]):
                        targets.add(json.loads(manifest)["document_sha256"])
        with closing(sqlite3.connect(working / "export_checkpoint.sqlite")) as checkpoint:
            source.backup(checkpoint)

        tokenizer, _, revision = resolve_local_tokenizer_with_revision(tokenizer_path)
        if tokenizer is None or revision != state["tokenizer_revision"]:
            raise ValueError("Successor requires the same pinned tokenizer")
        print(f"[reconciliation] {len(targets)} documents require targeted assembly, {pairs['checkpoint_rows']} verified base pairs",
              flush=True)

        with closing(sqlite3.connect(working / "export_checkpoint.sqlite")) as checkpoint:
            old_docs = dict(checkpoint.execute("SELECT document_sha256, snapshot_doc_pages FROM snapshot_docs"))
            aggregate = Counter()
            changes = Counter()
            with ExitStack() as stack:
                inputs = [stack.enter_context(path.open(encoding="utf-8")) for path in old_paths]
                outputs = [stack.enter_context(path.open("w", encoding="utf-8")) for path in new_paths]
                checkpoint.execute("DELETE FROM exported_section_hashes")
                checkpoint.execute("CREATE TEMP TABLE rerun (sha TEXT PRIMARY KEY)")
                checkpoint.execute("""CREATE TABLE IF NOT EXISTS predecessor_sections (
                    document_sha256 TEXT NOT NULL, row_id TEXT PRIMARY KEY,
                    membership_key TEXT NOT NULL, text_sha256 TEXT NOT NULL
                )""")
                checkpoint.execute("DELETE FROM predecessor_sections")
                checkpoint.execute("CREATE INDEX IF NOT EXISTS predecessor_sections_document ON predecessor_sections(document_sha256)")
                checkpoint.executemany("INSERT INTO rerun VALUES (?)", [(doc,) for doc in sorted(targets)])
                checkpoint.execute("DELETE FROM exported_pages_registry WHERE document_sha256 IN (SELECT sha FROM rerun)")
                checkpoint.execute("""UPDATE snapshot_docs SET export_status='pending',accepted_sections=0,
                    deferred_sections=0,quarantined_sections=0,validated_pages=0,exported_pages=0,
                    deferred_pages=0,quarantined_pages=0 WHERE document_sha256 IN (SELECT sha FROM rerun)""")
                for index, field in ((2, "DEFERRED_SECTIONS"), (3, "QUARANTINED_SECTIONS"), (4, "FOREIGN_SECTIONS")):
                    for line in inputs[index]:
                        record = json.loads(line)
                        provenance = record["provenance"] if index == 4 else record
                        if provenance["document_sha256"] in targets:
                            continue
                        outputs[index].write(line)
                        if index != 3 or record.get("kind") == "section":
                            aggregate[field] += 1
                        if index == 4:
                            aggregate["FOREIGN_LANGUAGE_TOKENS"] += provenance.get("training_tokens") or 0

                kept_pages = defaultdict(set)
                removed_pages = defaultdict(set)
                affected_sections = Counter()
                chapters = set()
                digests = set()
                for line, manifest in zip_longest(*inputs[:2]):
                    if line is None or manifest is None:
                        raise ValueError("Unequal base stream lengths")
                    original = json.loads(line)["text"]
                    prov = json.loads(manifest)
                    doc = prov["document_sha256"]
                    if doc in targets:
                        checkpoint.execute("INSERT INTO predecessor_sections VALUES (?,?,?,?)",
                                           (doc, prov["row_id"], section_membership_key(prov, original),
                                            prov["text_sha256"]))
                        continue
                    if trusted_base:
                        text, digest, errors = original, prov["text_sha256"], []
                    else:
                        audit = Counter()
                        text = normalize_uzbek_apostrophes(original, audit=audit)
                        changes["base_rows_scanned"] += 1
                        changes["base_rows_requiring_normalization"] += int(text != original)
                        changes.update({k: v for k, v in audit.items()
                                        if k.startswith("variant_") or k == "apostrophe_corrections"})
                        digest = hashlib.sha256(text.encode()).hexdigest()
                        final_audit = Counter()
                        checked_text = normalize_uzbek_apostrophes(text, audit=final_audit)
                        errors = unicode_section_issues(text, final_audit)
                        if checked_text != text:
                            errors.append("NON_IDEMPOTENT_APOSTROPHE_NORMALIZATION")
                    if digest in digests:
                        errors.append("NORMALIZED_DUPLICATE_EXCLUSION")
                    if errors:
                        changes.update(errors)
                        prov["normalization_revision"] = NORMALIZATION_REVISION
                        outputs[3].write(json.dumps({
                            **prov, "kind": "section", "quality_status": "QUARANTINED",
                            "hard_errors": errors, "text_preview": original[:300],
                        }, ensure_ascii=False) + "\n")
                        removed_pages[doc].update(prov["page_ids"])
                        affected_sections[doc] += 1
                        aggregate["QUARANTINED_SECTIONS"] += 1
                        continue
                    digests.add(digest)
                    record_training_row(checkpoint, outputs, aggregate, prov, text, original, digest, tokenizer, chapters)
                    kept_pages[doc].update(prov["page_ids"])

                for doc, pages in removed_pages.items():
                    lost = pages - kept_pages[doc]
                    partial = pages & kept_pages[doc]
                    checkpoint.executemany("DELETE FROM exported_pages_registry WHERE document_sha256=? AND page=?",
                                           [(doc, page) for page in lost])
                    checkpoint.executemany("""UPDATE exported_pages_registry SET coverage_status='partially_exported'
                        WHERE document_sha256=? AND page=?""", [(doc, page) for page in partial])
                    checkpoint.execute("""UPDATE snapshot_docs SET accepted_sections=accepted_sections-?,
                        quarantined_sections=quarantined_sections+?, exported_pages=exported_pages-?,
                        quarantined_pages=quarantined_pages+? WHERE document_sha256=?""",
                        (affected_sections[doc], affected_sections[doc], len(lost), len(lost), doc))

                for status, count in checkpoint.execute("SELECT coverage_status, COUNT(*) FROM exported_pages_registry GROUP BY 1"):
                    aggregate[status.upper() + "_PAGES"] = count
                aggregate["EXPORTED_UNIQUE_PAGES"] = sum(map(len, kept_pages.values()))
                if aggregate["EXPORTED_UNIQUE_PAGES"] != aggregate["FULLY_EXPORTED_PAGES"] + aggregate["PARTIALLY_EXPORTED_PAGES"]:
                    raise ValueError("Retained provenance and physical-page coverage disagree")
                eligible, deferred, quarantined = checkpoint.execute("""SELECT SUM(validated_pages), SUM(deferred_pages),
                    SUM(quarantined_pages) FROM snapshot_docs WHERE export_status='done'""").fetchone()
                aggregate["QUALITY_AUDITED_PAGES"] = sum(pages for doc, pages in old_docs.items() if doc not in targets)
                aggregate["FINAL_APPROVED_PAGES"] = eligible or 0
                aggregate["DEFERRED_PAGES"] = deferred or 0
                aggregate["QUARANTINED_PAGES"] = quarantined or 0
                aggregate["LEGACY_OTHER_EXCLUDED_PAGES"] = (
                    aggregate["QUALITY_AUDITED_PAGES"] - aggregate["EXPORTED_UNIQUE_PAGES"]
                    - aggregate["DEFERRED_PAGES"] - aggregate["QUARANTINED_PAGES"]
                )
                if aggregate["LEGACY_OTHER_EXCLUDED_PAGES"] < 0:
                    raise ValueError("Retained coverage exceeds frozen membership")
                aggregate["TOTAL_DOCUMENTS"] = sum(bool(pages) for pages in kept_pages.values())
                aggregate["TOTAL_CHAPTERS"] = len(chapters)
                offsets = sync_streams(dict(zip(OFFSET_KEYS, new_paths, strict=True)), outputs)
                set_state(checkpoint, **offsets, running_agg_json=dict(aggregate),
                          export_status="EXPORTING", docs_completed=len(old_docs)-len(targets),
                          recovery_revisions_json=revisions, normalization_revision=NORMALIZATION_REVISION,
                          quality_audited_pages=aggregate["QUALITY_AUDITED_PAGES"],
                          validated_pages=aggregate["FINAL_APPROVED_PAGES"],
                          exported_pages=aggregate["EXPORTED_UNIQUE_PAGES"],
                          fully_exported_pages=aggregate["FULLY_EXPORTED_PAGES"],
                          partially_exported_pages=aggregate["PARTIALLY_EXPORTED_PAGES"],
                          deferred_pages=aggregate["DEFERRED_PAGES"],
                          quarantined_pages=aggregate["QUARANTINED_PAGES"],
                          completed_sections=aggregate["TOTAL_SECTIONS"], jsonl_rows=aggregate["TOTAL_JSONL_ROWS"],
                          training_tokens=aggregate["TOTAL_TRAINING_TOKENS"], jsonl_size_bytes=offsets["tmp_jsonl_bytes"])

        stats = run_milestone_export(
            output_dir=working, frozen_from=frozen, tokenizer_path=tokenizer_path,
            quality_reader=source, quality_read_at=read_at,
        )
        reads.close()
        try:
            with closing(sqlite3.connect((working / "export_checkpoint.sqlite").as_uri() + "?mode=ro", uri=True)) as checkpoint:
                report = audit_normalization(new_paths[0], get_state(checkpoint))
        except ValueError as error:
            with closing(sqlite3.connect(working / "export_checkpoint.sqlite")) as checkpoint:
                set_state(checkpoint, export_status="FAILED_UNICODE", integrity_error=str(error))
            rejected = output.with_name(output.name + ".failed-unicode")
            if not rejected.exists():
                working.rename(rejected)
            raise
        report.update(migration=dict(changes), provenance_sha256=_sha256_file(new_paths[1]),
                      base_stage=base.name, targeted_documents=len(targets))
        atomic_json(working / "incremental_documents.json", {
            "base_stage": base.name, "reassembled_documents": {
                doc: revisions.get(doc) for doc in sorted(targets)
            },
        }, fsync=True)
        atomic_json(working / "normalization_report.json", report, fsync=True)
        working.rename(output)
        fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return {**stats, "reassembled_documents": len(targets), "normalization": report}


def section_membership_key(prov, text):
    """Compare assembled membership without treating canonical punctuation as a new heading."""
    from uzbek_corpus.pipeline.milestone_source import source_key

    unit = prov.get("unit_type", "logical_section")
    title = text.split("\n", 1)[0] if unit == "dictionary_entry" else (prov.get("heading") or "")
    return json.dumps([prov.get("section_anchor_page"), prov["page_ids"], unit,
                       source_key(normalize_uzbek_apostrophes(title))], ensure_ascii=False)


def retain_section_identities(conn, doc, sections):
    """Reuse a unique predecessor identity when the section's membership is unchanged."""
    previous = defaultdict(list)
    for row_id, key, digest in conn.execute(
        "SELECT row_id,membership_key,text_sha256 FROM predecessor_sections WHERE document_sha256=?", (doc,),
    ):
        previous[key].append((row_id, digest))
    if not previous:
        return
    keys = [section_membership_key(section["provenance"], section["text"]) for section in sections]
    counts = Counter(keys)
    current_ids = {section["provenance"]["row_id"] for section in sections}
    for section, key in zip(sections, keys, strict=True):
        if counts[key] != 1 or len(previous[key]) != 1:
            continue
        old_id, old_digest = previous[key][0]
        prov = section["provenance"]
        if old_id == prov["row_id"] or old_id not in current_ids:
            prov.update(row_id=old_id, section_id=old_id)
            if prov["text_sha256"] != old_digest:
                prov["previous_text_sha256"] = old_digest


def record_training_row(conn, outputs, totals, prov, text, original, digest, tokenizer, chapters):
    """Write an unchanged section identity with current bytes, index and token count."""
    tokens = prov["training_tokens"]
    if text != original:
        prov["previous_text_sha256"] = prov["text_sha256"]
        tokens = len(tokenizer.encode(text, add_special_tokens=False))
        prov.update(text_sha256=digest, content_sha256=digest, characters=len(text), char_count=len(text),
                    words=len(text.split()), training_tokens=tokens, token_count=tokens)
    totals["TOTAL_JSONL_ROWS"] += 1
    prov["row_index"] = totals["TOTAL_JSONL_ROWS"]
    prov["normalization_revision"] = NORMALIZATION_REVISION
    outputs[0].write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    outputs[1].write(json.dumps(prov, ensure_ascii=False) + "\n")
    conn.execute("INSERT INTO exported_section_hashes VALUES (?,?,?)", (digest, prov["row_id"], prov["row_index"]))
    totals["TOTAL_SECTIONS"] += 1
    totals["TOTAL_TRAINING_TOKENS"] += tokens
    for field in ("paragraphs", "formulas", "tables", "footnotes"):
        totals["TOTAL_" + field.upper()] += prov[field[:-1] + "_count"]
    totals["TOTAL_CHARACTERS"] += len(text)
    totals["TOTAL_WORDS"] += len(text.split())
    totals["CROSS_PAGE_SECTIONS"] += len(prov["page_ids"]) > 1
    totals["DICTIONARY_ENTRIES"] += prov.get("unit_type") == "dictionary_entry"
    for model in prov["inference_models"]:
        totals[f"MODEL_SECTIONS::{model}"] += 1
    if prov["chapter"]:
        chapters.add((prov["document_sha256"], prov["chapter"]))
    language = prov["language"]
    bucket = "BILINGUAL" if language.startswith("bilingual_") else language.upper()
    totals[f"{bucket}_TOKENS"] += tokens
