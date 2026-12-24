"""Assemble the frozen primary correction artifacts without editing decoded text."""

import argparse
import hashlib
import json
import multiprocessing
import os
import random
import shutil
import sqlite3
import struct
import tempfile
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from contextlib import ExitStack, closing
from itertools import zip_longest
from pathlib import Path

from uzbek_corpus.config import MILESTONE_1M_DIR, QUALITY_DB, ROOT
from uzbek_corpus.db import exclusive_lock
from uzbek_corpus.pipeline.milestone_package import _catalog_by_digest
from uzbek_corpus.pipeline.milestone_source import source_key
from uzbek_corpus.pipeline.milestone_staging import prepare_streams, sync_streams
from uzbek_corpus.storage import atomic_json
from uzbek_corpus.validators.block_classifier import SECTION_BOUNDARY_CLASSES, classify_block_role

VERSION = "CPT-v1.0.0-DRAFT-SECTION-ONLY"
DRAFT = MILESTONE_1M_DIR / "draft-section-only"
FROZEN = MILESTONE_1M_DIR / "export_checkpoint.sqlite"
REGISTRY = ROOT / "version_registry" / "dataset_registry.sqlite"
CACHE = MILESTONE_1M_DIR / "sec-v1.1-reconciled" / "provenance_manifest.jsonl.tmp"
NAMES = ("uzbek_corpus_1m_draft.jsonl", "section_provenance.jsonl", "pdf_manifest.jsonl")
SEPARATOR = "\n\n"
BLOCK_POSITION = struct.Struct(">IIQ")
SCHEMA = """
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    ordinal INTEGER PRIMARY KEY, document_sha256 TEXT UNIQUE NOT NULL,
    input_blocks_sha256 TEXT NOT NULL, totals TEXT NOT NULL, missing TEXT NOT NULL
);
"""


def connect_readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)


def line_bytes(value):
    try:
        return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    except UnicodeEncodeError:
        # JSON escape sequences preserve even an original unpaired surrogate.
        return (json.dumps(value, ensure_ascii=True, separators=(",", ":")) + "\n").encode()


def text_bytes(text):
    return text.encode("utf-8", errors="surrogatepass")


def add_input_block(digest, page, index, text):
    raw = text_bytes(text)
    digest.update(BLOCK_POSITION.pack(page, index, len(raw)))
    digest.update(raw)


def pinned_inventory(frozen):
    with closing(connect_readonly(frozen)) as conn:
        state = dict(conn.execute("SELECT key,value FROM milestone_state"))
        docs = conn.execute("""SELECT document_sha256, source, pdf_path, snapshot_doc_pages,
            total_doc_pages, doc_complete_in_snapshot FROM snapshot_docs ORDER BY document_sha256""").fetchall()
        members = conn.execute("SELECT COUNT(*) FROM snapshot_pages").fetchone()[0]
    if (state.get("snapshot_status") != "FROZEN" or members != int(state["snapshot_corrected_pages"])
            or members != sum(row[3] for row in docs) or len(docs) != int(state["snapshot_documents"])):
        raise ValueError("Frozen snapshot membership totals disagree")
    return docs, members


def load_boundary_cache(path):
    cached = defaultdict(dict)
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                title = row.get("heading")
                page = row.get("section_anchor_page")
                if title and page:
                    cached[row["document_sha256"]][page, source_key(title)] = (
                        "DICTIONARY_ENTRY" if row.get("unit_type") == "dictionary_entry" else "SECTION_HEADING"
                    )
    return cached


def outline_keys(path):
    try:
        import pymupdf

        with pymupdf.open(path) as pdf:
            return {(page, source_key(title)): level for level, title, page in pdf.get_toc(simple=True)
                    if page > 0 and title}
    except (OSError, RuntimeError, ValueError):
        return {}


_WORKER_DBS = ()


def worker_init(paths):
    global _WORKER_DBS
    _WORKER_DBS = tuple(connect_readonly(path) if path.is_file() else None for path in paths)


def read_corrected_artifact(path, sha, job):
    if not path:
        return None, "NO_FROZEN_CORRECTION_PATH", 0
    try:
        with open(path, "rb") as stream:
            before = os.fstat(stream.fileno())
            raw = stream.read()
            after = os.fstat(stream.fileno())
    except FileNotFoundError:
        return None, "CORRECTION_FILE_MISSING", 0
    except OSError:
        return None, "CORRECTION_FILE_UNREADABLE", 0
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"Frozen correction file changed while reading {path}")
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError("Expected a JSON object")
    except (ValueError, UnicodeError):
        return None, "CORRECTION_JSON_UNREADABLE", len(raw)
    if obj.get("sha256") not in (None, sha) or obj.get("job_id") not in (None, job):
        return None, "CORRECTION_ARTIFACT_IDENTITY_MISMATCH", len(raw)
    corrected = obj.get("corrected")
    pages = corrected.get("pages") if isinstance(corrected, dict) else None
    if not isinstance(pages, list):
        return None, "NO_CORRECTED_PAGE_LIST", len(raw)
    by_page = {}
    for page in pages:
        if not isinstance(page, dict) or not isinstance(page.get("page"), int) or isinstance(page["page"], bool):
            continue
        number = page["page"]
        if number in by_page and by_page[number] != page:
            raise ValueError(f"Conflicting corrected records for physical page {number} in {path}")
        by_page[number] = page
    flags = defaultdict(set)
    for flag in obj.get("flags") or ():
        if isinstance(flag, dict) and isinstance(flag.get("reason"), str):
            flags[flag.get("page")].add(flag["reason"])
    model = next((obj[key] for key in ("inference_model_id", "served_model_id", "model")
                  if isinstance(obj.get(key), str) and obj[key]), None)
    return (by_page, flags, model), None, len(raw)


def original_blocks(page):
    """Read original text fields and keep source block ordinals."""
    blocks = page.get("blocks")
    if not isinstance(blocks, list):
        raw = page.get("text")
        return ([(0, {"text": raw})], False) if isinstance(raw, str) and raw else ([], True)
    good = []
    malformed = False
    for index, block in enumerate(blocks):
        if not isinstance(block, dict) or not isinstance(block.get("text"), str):
            malformed = True
        elif block["text"]:
            good.append((index, block))
    if not good and isinstance(page.get("text"), str) and page["text"]:
        return [(0, {"text": page["text"]})], malformed
    return good, malformed


def role_for_boundary(block, number, index, cache, outline, repeated):
    btype = block.get("type")
    explicit = block.get("structural_role")
    if btype in {"table", "formula", "caption", "footnote", "list", "poetry"}:
        return None, None
    raw = block["text"]
    if btype != "heading" and explicit not in SECTION_BOUNDARY_CLASSES and explicit != "DICTIONARY_ENTRY" and (
            (not cache and not outline) or len(raw) > 220):
        return None, None
    key = source_key(raw)
    if index == 0 and key in repeated:
        return None, None
    evidence = (number, key)
    declared = explicit or cache.get(evidence)
    if declared == "DICTIONARY_ENTRY":
        return declared, "existing_entry"
    outline_level = outline.get(evidence)
    if btype != "heading" and declared not in SECTION_BOUNDARY_CLASSES and outline_level is None:
        return None, None
    role = classify_block_role(block, page_index=number - 1, block_index=index)["role"]
    if role in {"PAGE_NUMBER", "RUNNING_HEADER", "FIGURE_CAPTION", "TABLE_CAPTION", "WATERMARK", "FORMULA"}:
        return None, None
    if outline_level is not None:
        level = max(1, outline_level)
        return ("CHAPTER_HEADING" if level == 1 else "SECTION_HEADING" if level == 2
                else "SUBSECTION_HEADING"), "pdf_bookmark"
    if role in SECTION_BOUNDARY_CLASSES - {"SECTION_HEADING"}:
        return role, "deterministic_heading_role"
    if declared in SECTION_BOUNDARY_CLASSES:
        return declared, "existing_section_boundary"
    if role in SECTION_BOUNDARY_CLASSES:
        return role, "corrected_heading_tag"
    return None, None


def assemble_document(task):
    ordinal, doc, catalog, cache = task
    sha, source, pdf, snapshot_pages, document_pages, doc_complete = doc
    frozen, quality, registry = _WORKER_DBS
    membership = frozen.execute("""SELECT page,job_id,output_path,correction_status,inference_model
        FROM snapshot_pages WHERE document_sha256=? ORDER BY page""", (sha,)).fetchall()
    if len(membership) != snapshot_pages:
        raise ValueError(f"Page count changed in frozen document {sha}")
    quality_by_page = {
        (job, pg): (status, json.loads(original), json.loads(remaining))
        for job, pg, status, original, remaining in quality.execute(
            """SELECT job_id,page,canonical_status,original_reasons_json,remaining_reasons_json
            FROM page_quality WHERE document_sha256=?""", (sha,))
    } if quality is not None else {}
    lineage = {
        (job, pg): (model, evidence) for job, pg, model, evidence in registry.execute(
            """SELECT primary_job_id,physical_page,primary_model_id,primary_provenance_status
            FROM page_lineage WHERE document_sha256=?""", (sha,))
    } if registry is not None else {}
    jobs = Counter((job, path) for _, job, path, *_ in membership)
    artifacts = {}
    available = []
    page_metadata = {}
    missing = []
    totals = Counter(snapshot_pages=snapshot_pages)
    input_digest = hashlib.sha256()
    for number, job, path, correction_status, frozen_model in membership:
        key = (job, path)
        if key not in artifacts:
            artifact, error, bytes_read = read_corrected_artifact(path, sha, job)
            artifacts[key] = artifact, error
            totals["input_bytes"] += bytes_read
        artifact, error = artifacts[key]
        jobs[key] -= 1
        if jobs[key] == 0:
            del artifacts[key]
        if error:
            missing.append({"page": number, "job_id": job, "correction_path": path, "reason": error})
            continue
        pages, flags, declared_model = artifact
        page = pages.get(number)
        if page is None:
            missing.append({"page": number, "job_id": job, "correction_path": path, "reason": "PAGE_ABSENT_FROM_ARTIFACT"})
            continue
        blocks, malformed = original_blocks(page)
        if not blocks:
            missing.append({"page": number, "job_id": job, "correction_path": path,
                            "reason": "UNREADABLE_CORRECTED_TEXT" if malformed else "NO_CORRECTED_TEXT"})
            continue
        if malformed:
            missing.append({"page": number, "job_id": job, "correction_path": path,
                            "reason": "PARTIALLY_UNREADABLE_BLOCKS", "partially_covered": True})
        for index, block in blocks:
            add_input_block(input_digest, number, index, block["text"])
        totals["covered_pages"] += 1
        totals["source_blocks"] += len(blocks)
        status, original, remaining = quality_by_page.get((job, number), (None, (), ()))
        registry_model, source_evidence = lineage.get((job, number), (None, None))
        if declared_model:
            model, evidence = declared_model, "CORRECTION_ARTIFACT"
        elif frozen_model:
            model, evidence = frozen_model, "FROZEN_SNAPSHOT"
        elif registry_model and registry_model != "UNKNOWN":
            model, evidence = registry_model, source_evidence
        else:
            model, evidence = None, None
        page_metadata[number] = [
            {"page": number, "job_id": job, "correction_path": path, "correction_status": correction_status,
             "correction_model": model, "model_evidence": evidence, "quality_status": status,
             "quality_flags": sorted(set(original) | set(remaining) | flags[number] | flags[None])},
            bool(page.get("continues_from_previous")), bool(page.get("continues_to_next")), malformed,
        ]
        available.append((number, blocks))

    # Existing boundary metadata is consulted only to classify unchanged block strings.
    outline = outline_keys(pdf) if available else {}
    repeated = {k for k, count in Counter(
        source_key(blocks[0][1]["text"]) for _, blocks in available
        if blocks[0][1].get("type") == "heading"
    ).items() if count >= 3}
    sections = []
    fragments = []
    spans = []
    issues = set()
    uncertain = set()
    titles = []
    hierarchy = {}
    has_body = False
    last_page = 0
    boundary_kind = None

    def finish():
        nonlocal fragments, spans, issues, uncertain, titles, has_body, boundary_kind
        if not fragments:
            return
        body = SEPARATOR.join(fragments)
        page_ids = list(dict.fromkeys(segment[0] for segment in spans))
        start_page, start_index, _ = spans[0]
        row_id = hashlib.sha256(f"{sha}:{start_page}:{start_index}".encode()).hexdigest()[:24]
        chosen = [page_metadata[n][0] for n in page_ids]
        prov = {
            "section_id": row_id, "document_sha256": sha, "pdf_filename": Path(pdf).name,
            "source": source, "source_url": catalog.get("source_url"), "page_ids": page_ids,
            "title": titles[-1] if titles else None, "headings": titles, "hierarchy": dict(hierarchy),
            "section_completeness": "incomplete" if issues else "boundary_uncertain" if uncertain else "complete",
            "incomplete_reasons": sorted(issues), "boundary_uncertainty": sorted(uncertain),
            "boundary_evidence": boundary_kind, "correction_provenance": chosen,
            "quality_flags": sorted({f for meta in chosen for f in meta["quality_flags"]}),
            "content_sha256": hashlib.sha256(text_bytes(body)).hexdigest(), "source_block_spans": spans,
        }
        totals["incomplete_sections"] += bool(issues)
        totals["uncertain_sections"] += bool(uncertain)
        sections.append((line_bytes({"text": body}), prov))
        fragments, spans, issues, uncertain, titles = [], [], set(), set(), []
        has_body = False
        boundary_kind = None

    missing_set = {entry["page"] for entry in missing if not entry.get("partially_covered")}
    for number, blocks in available:
        _, continues_from, _, malformed = page_metadata[number]
        gap = number != last_page + 1
        if gap and fragments:
            issues.add("GAP_AFTER_SECTION_FRAGMENT")
            finish()
            hierarchy.clear()
        for block_number, (index, block) in enumerate(blocks):
            role, evidence = role_for_boundary(block, number, index, cache, outline, repeated)
            if (role == "DICTIONARY_ENTRY" and fragments) or (role and has_body):
                finish()
            if not fragments:
                if not role and block_number == 0 and (gap or continues_from):
                    issues.add("GAP_BEFORE_SECTION_FRAGMENT" if gap else "CONTINUATION_AT_SECTION_START")
                if not role:
                    uncertain.add("NO_EXPLICIT_START_HEADING")
            elif block_number == 0 and not role and not continues_from and not page_metadata[last_page][2]:
                uncertain.add("CONTIGUOUS_PAGES_WITHOUT_EXPLICIT_CONTINUATION")
            if malformed:
                issues.add("PARTIALLY_UNREADABLE_SOURCE_PAGE")
            raw = block["text"]
            if role:
                level = {"CHAPTER_HEADING": 1, "SUBSECTION_HEADING": 3}.get(role, 2)
                for child in range(level, 4):
                    hierarchy.pop(str(child), None)
                hierarchy[str(level)] = raw
                titles.append(raw)
                boundary_kind = evidence
                if evidence == "corrected_heading_tag":
                    uncertain.add("CORRECTED_HEADING_WITHOUT_CACHED_SOURCE_BOUNDARY")
                if role == "DICTIONARY_ENTRY":
                    has_body = True
            else:
                has_body |= block.get("type") != "heading"
            fragments.append(raw)
            if spans and spans[-1][0] == number and spans[-1][1] + len(spans[-1][2]) == index:
                spans[-1][2].append(len(raw))
            else:
                spans.append([number, index, [len(raw)]])
        last_page = number

    if fragments:
        if last_page in page_metadata and page_metadata[last_page][2]:
            issues.add("CONTINUATION_AT_END_OF_AVAILABLE_TEXT")
        if not doc_complete or last_page < membership[-1][0]:
            issues.add("DOCUMENT_END_OUTSIDE_AVAILABLE_SNAPSHOT")
        finish()

    totals["missing_pages"] = len(missing_set)
    totals["partially_unreadable_pages"] = len(missing) - len(missing_set)
    totals["covered_documents"] = int(bool(available))
    totals["rows"] = len(sections)
    manifest = {
        "ordinal": ordinal, "document_sha256": sha, "pdf_filename": Path(pdf).name, "pdf_path": pdf,
        "source": source, **catalog, "snapshot_pages": snapshot_pages, "document_pages": document_pages,
        "document_complete_in_snapshot": bool(doc_complete), "covered_pages": totals["covered_pages"],
        "rows": len(sections), "missing_or_unreadable": missing,
    }
    return ordinal, sha, sections, manifest, totals, input_digest.hexdigest()


def ordered_documents(tasks, workers, paths, heartbeat=lambda: None):
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=worker_init, initargs=(paths,)) as pool:
        tasks = iter(tasks)
        pending = deque(pool.submit(assemble_document, task) for task in take(tasks, workers * 2))
        while pending:
            try:
                result = pending[0].result(timeout=2)
            except TimeoutError:
                heartbeat()
                continue
            pending.popleft()
            if (task := next(tasks, None)) is not None:
                pending.append(pool.submit(assemble_document, task))
            yield result


def take(items, count):
    for _ in range(count):
        value = next(items, None)
        if value is None:
            break
        yield value


def document_tasks(docs, catalog, cache):
    for number, doc in docs:
        yield number, doc, catalog.get((doc[1], doc[0]), {}), cache.get(doc[0], {})


def write_document(streams, result, row_index):
    _, _, sections, manifest, _, _ = result
    for offset, (text_line, provenance) in enumerate(sections, 1):
        provenance["row_index"] = row_index + offset
        streams[0].write(text_line)
        streams[1].write(line_bytes(provenance))
    streams[2].write(line_bytes(manifest))


def benchmark(docs, output, catalog, cache, paths, worker_counts):
    shuffled = list(enumerate(docs, 1))
    random.Random(41092).shuffle(shuffled)
    sampled = []
    pages = 0
    for item in shuffled:
        sampled.append(item)
        pages += item[1][3]
        if pages >= 10000:
            break
    sampled.sort()
    metrics = []
    for workers in worker_counts:
        started = time.monotonic()
        totals = Counter()
        with tempfile.TemporaryDirectory(prefix="benchmark-", dir=output) as scratch, ExitStack() as stack:
            streams = [stack.enter_context((Path(scratch) / name).open("wb", buffering=2**20)) for name in NAMES]
            for result in ordered_documents(document_tasks(sampled, catalog, cache), workers, paths):
                write_document(streams, result, totals["rows"])
                totals.update(result[4])
            for stream in streams:
                stream.flush()
                os.fsync(stream.fileno())
            written = sum(s.tell() for s in streams)
        elapsed = time.monotonic() - started
        result = {
            "workers": workers, "pages": pages, "documents": len(sampled), "rows": totals["rows"],
            "seconds": round(elapsed, 2), "pages_per_second": round(pages / elapsed, 2),
            "documents_per_second": round(len(sampled) / elapsed, 2),
            "rows_per_second": round(totals["rows"] / elapsed, 2),
            "input_mib_per_second": round(totals["input_bytes"] / elapsed / 2**20, 2),
            "output_mib_per_second": round(written / elapsed / 2**20, 2),
        }
        metrics.append(result)
        print(json.dumps({"benchmark": result}), flush=True)
    best = max(row["pages_per_second"] for row in metrics)
    # Keep the lower worker count if it is within timing noise of the fastest trial.
    selected = min(row["workers"] for row in metrics if row["pages_per_second"] >= best * 0.95)
    return selected, metrics


def save_progress(output, status, totals, documents, total_docs, total_pages, elapsed,
                  size, current_rate=0, **extra):
    processed = totals["snapshot_pages"]
    remaining = total_pages - processed
    average = processed / max(elapsed, 0.01)
    atomic_json(output / "export_progress.json", {
        "version": VERSION, "status": status, "total_snapshot_pages": total_pages,
        "processed_unique_pages": processed, "remaining_pages": remaining,
        "processed_documents": documents, "remaining_documents": total_docs - documents,
        "progress_pct": round(processed / total_pages * 100, 4), "current_pages_per_second": round(current_rate, 2),
        "average_pages_per_second": round(average, 2), "jsonl_rows": totals["rows"],
        "dataset_size_bytes": size, "elapsed_seconds": round(elapsed, 2),
        "estimated_remaining_seconds": round(remaining / current_rate) if current_rate > 0 else None,
        "missing_source_pages": totals["missing_pages"], **extra,
    })


def verify_streams(paths, checkpoint, docs, frozen_path):
    hashes = {name: hashlib.sha256() for name in NAMES}
    stats = Counter()
    seen_sections = set()
    with ExitStack() as stack:
        text, prov, pdfs = [stack.enter_context(path.open("rb", buffering=2**20)) for path in paths]
        frozen = stack.enter_context(closing(connect_readonly(frozen_path)))
        pairs = enumerate(zip_longest(text, prov), 1)
        current = next(pairs, None)
        for ordinal, sha, expected, metadata in checkpoint.execute(
                "SELECT ordinal,document_sha256,input_blocks_sha256,totals FROM documents ORDER BY ordinal"):
            doc = docs[ordinal - 1]
            if sha != doc[0]:
                raise ValueError(f"Checkpoint document order differs at {ordinal}")
            doc_totals = Counter(json.loads(metadata))
            manifest_line = pdfs.readline()
            hashes[NAMES[2]].update(manifest_line)
            manifest = json.loads(manifest_line)
            if (manifest["document_sha256"], manifest["ordinal"], manifest["rows"]) != (sha, ordinal, doc_totals["rows"]):
                raise ValueError(f"PDF manifest mismatch at document {ordinal}")
            members = {n for n, in frozen.execute("SELECT page FROM snapshot_pages WHERE document_sha256=?", (sha,))}
            if len(members) != doc[3] or any(entry["page"] not in members for entry in manifest["missing_or_unreadable"]):
                raise ValueError(f"Draft PDF manifest references a page outside the snapshot at document {ordinal}")
            digest = hashlib.sha256()
            previous = (0, -1)
            covered = set()
            count = 0
            for _ in range(doc_totals["rows"]):
                if current is None or None in current[1]:
                    raise ValueError("Training and provenance streams have mismatched lengths")
                index, (text_line, prov_line) = current
                hashes[NAMES[0]].update(text_line)
                hashes[NAMES[1]].update(prov_line)
                record, meta = json.loads(text_line.decode("utf-8")), json.loads(prov_line.decode("utf-8"))
                if set(record) != {"text"} or not isinstance(record["text"], str):
                    raise ValueError(f"Invalid training row {index}")
                body = record["text"]
                if (index != meta["row_index"] or sha != meta["document_sha256"]
                        or hashlib.sha256(text_bytes(body)).hexdigest() != meta["content_sha256"]):
                    raise ValueError(f"Provenance mismatch at row {index}")
                first_page, first_index, _ = meta["source_block_spans"][0]
                expected_id = hashlib.sha256(f"{sha}:{first_page}:{first_index}".encode()).hexdigest()[:24]
                if meta["section_id"] != expected_id or expected_id in seen_sections:
                    raise ValueError(f"Invalid or duplicate section ID at row {index}")
                seen_sections.add(expected_id)
                offset = 0
                row_pages = set()
                for page, start_index, lengths in meta["source_block_spans"]:
                    if page not in members:
                        raise ValueError(f"Page outside frozen membership in row {index}")
                    row_pages.add(page)
                    for block_index, length in enumerate(lengths, start_index):
                        if (page, block_index) <= previous or length < 1:
                            raise ValueError(f"Duplicated or unordered source block in row {index}")
                        if offset:
                            if not body.startswith(SEPARATOR, offset):
                                raise ValueError(f"Invalid inserted block separator in row {index}")
                            offset += len(SEPARATOR)
                        add_input_block(digest, page, block_index, body[offset:offset + length])
                        offset += length
                        previous = page, block_index
                        count += 1
                if offset != len(body) or sorted(row_pages) != meta["page_ids"]:
                    raise ValueError(f"Invalid source block spans for row {index}")
                covered.update(row_pages)
                stats["checked_rows"] += 1
                current = next(pairs, None)
            if count != doc_totals["source_blocks"] or digest.hexdigest() != expected or len(covered) != doc_totals["covered_pages"]:
                raise ValueError(f"Source block preservation check failed for document {sha}")
            if covered | {entry["page"] for entry in manifest["missing_or_unreadable"]} != members:
                raise ValueError(f"Unaccounted source pages in document {sha}")
            stats["checked_blocks"] += count
            stats["checked_pdfs"] += 1
        if current is not None or pdfs.read(1):
            raise ValueError("Uncommitted records beyond the verified draft")
    return {**stats, "passed": True, "jsonl_schema": True, "paired_provenance": True,
            "unique_section_ids": True, "source_order": True, "exact_source_blocks": True,
            "frozen_membership": True}, {name: digest.hexdigest() for name, digest in hashes.items()}


def state_read(conn):
    return {key: json.loads(value) for key, value in conn.execute("SELECT key,value FROM state")}


def state_write(conn, records):
    conn.executemany("INSERT OR REPLACE INTO state VALUES (?,?)",
                     [(key, json.dumps(value)) for key, value in records.items()])


def export(output, frozen, workers, worker_counts):
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / "draft_export.lock"), closing(sqlite3.connect(output / "export_checkpoint.sqlite")) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.executescript(SCHEMA)
        state = state_read(conn)
        if state.get("status") == "COMPLETED" and (output / "SHA256SUMS").is_file():
            progress = output / "export_progress.json"
            if progress.is_file() and json.loads(progress.read_text())["status"] == "COMPLETED":
                return
        docs, total_pages = pinned_inventory(frozen)
        if frozen == FROZEN and (total_pages, len(docs)) != (1000092, 8181):
            raise ValueError("Unexpected production frozen milestone scope")
        if not state and shutil.disk_usage(output).free < 12 * 2**30:
            raise RuntimeError("Insufficient space for the draft and production reserve")
        # The original frozen checkpoint and primary correction files are immutable under production policy.
        inventory = [str(frozen), frozen.stat().st_ino, total_pages, len(docs)]
        if state.get("inventory", inventory) != inventory:
            raise ValueError("Draft checkpoint belongs to a different frozen inventory")
        if state and state.get("version") != VERSION:
            raise ValueError("Draft checkpoint belongs to a different export format")
        workflow_started_at = state.get("workflow_started_at", time.time() - state.get("seconds", 0)
                                        - sum(trial["seconds"] for trial in state.get("benchmark", ())))
        with conn:
            state_write(conn, {"workflow_started_at": workflow_started_at, "inventory": inventory, "version": VERSION})
        benchmark_result = state.get("benchmark", [])
        workers = workers or state.get("workers")
        paths = (frozen, QUALITY_DB, REGISTRY)
        catalog = _catalog_by_digest()
        cache = load_boundary_cache(CACHE)
        if not workers:
            save_progress(output, "BENCHMARKING", Counter(), 0, len(docs), total_pages, 0, 0,
                          worker_counts=worker_counts)
            workers, benchmark_result = benchmark(docs, output, catalog, cache, paths, worker_counts)
        with conn:
            state_write(conn, {"inventory": inventory, "version": VERSION, "workers": workers, "benchmark": benchmark_result})
        totals = Counter(state.get("totals", {}))
        done = state.get("docs_done", 0)
        previous_elapsed = state.get("seconds", 0)
        started = time.monotonic()
        if state.get("status") not in ("VERIFIED", "COMPLETED"):
            streams_paths = {name: output / (name + ".tmp") for name in NAMES}
            prepare_streams(streams_paths, state.get("offsets", {}), has_committed_docs=bool(done))
            since_commit = done
            last_time = time.monotonic()
            last_pages = totals["snapshot_pages"]
            with ExitStack() as stack:
                out = [stack.enter_context(path.open("ab", buffering=2**20)) for path in streams_paths.values()]

                def commit(force=False):
                    nonlocal last_time, last_pages, since_commit
                    now = time.monotonic()
                    if not force and now - last_time < 5 and done - since_commit < 128:
                        return
                    offsets = sync_streams(streams_paths, out) if since_commit != done or force else {
                        name: stream.tell() for name, stream in zip(NAMES, out, strict=True)
                    }
                    elapsed = previous_elapsed + now - started
                    state_write(conn, {"status": "EXPORTING", "docs_done": done, "totals": dict(totals),
                                       "offsets": offsets, "seconds": elapsed})
                    conn.commit()
                    rate = (totals["snapshot_pages"] - last_pages) / max(0.01, now - last_time)
                    save_progress(output, "EXPORTING", totals, done, len(docs), total_pages, elapsed,
                                  offsets[NAMES[0]], rate, workers=workers)
                    last_time, last_pages, since_commit = now, totals["snapshot_pages"], done

                tasks = document_tasks(enumerate(docs[done:], done + 1), catalog, cache)
                for result in ordered_documents(tasks, workers, paths, commit):
                    ordinal, sha, _, manifest, counts, digest = result
                    if ordinal != done + 1:
                        raise ValueError("Draft document order changed")
                    write_document(out, result, totals["rows"])
                    conn.execute("INSERT INTO documents VALUES (?,?,?,?,?)",
                                 (ordinal, sha, digest, json.dumps(counts), json.dumps(manifest["missing_or_unreadable"])))
                    totals.update(counts)
                    done = ordinal
                    commit()
                commit(force=True)
            try:
                saved = state_read(conn)
                save_progress(output, "VERIFYING_STRUCTURE", totals, done, len(docs), total_pages,
                              saved["seconds"], saved["offsets"][NAMES[0]], workers=workers)
                integrity, sha256s = verify_streams(tuple(streams_paths.values()), conn, docs, frozen)
                if done != len(docs) or totals["snapshot_pages"] != total_pages or integrity["checked_rows"] != totals["rows"]:
                    raise ValueError("Draft counts do not match frozen inventory")
            except (ValueError, OSError):
                save_progress(output, "FAILED_INTEGRITY", totals, done, len(docs), total_pages,
                              saved["seconds"], saved["offsets"][NAMES[0]])
                raise
            with conn:
                state_write(conn, {"status": "VERIFIED", "integrity": integrity, "checksums": sha256s})
            state = state_read(conn)

        finalize(output, conn, state, totals, done, len(docs), total_pages, workers, benchmark_result)


def finalize(output, conn, state, totals, done, total_docs, total_pages, workers, benchmark_result):
    size = state["offsets"][NAMES[0]]
    elapsed = state["seconds"]
    coverage = {
        "version": VERSION, "snapshot_pages": total_pages, "covered_pages": totals["covered_pages"],
        "missing_pages": totals["missing_pages"], "partially_unreadable_pages": totals["partially_unreadable_pages"],
        "source_coverage_pct": round(totals["covered_pages"] / total_pages * 100, 6),
        "snapshot_documents": total_docs, "covered_documents": totals["covered_documents"],
        "incomplete_sections": totals["incomplete_sections"], "boundary_uncertain_sections": totals["uncertain_sections"],
        "missing_by_document": [{"document_sha256": sha, "pages": json.loads(pages)}
                                for sha, pages in conn.execute("SELECT document_sha256,missing FROM documents WHERE missing<>'[]'")],
    }
    atomic_json(output / "coverage_report.json", coverage)
    atomic_json(output / "dataset_statistics.json", {
        **coverage, **totals, "status": "DRAFT_STRUCTURALLY_VERIFIED", "dataset_size_bytes": size,
        "average_pages_per_second": round(total_pages / max(0.01, elapsed), 2),
        "average_documents_per_second": round(total_docs / max(0.01, elapsed), 2),
        "average_rows_per_second": round(totals["rows"] / max(0.01, elapsed), 2),
        "input_mib_per_second": round(totals["input_bytes"] / max(0.01, elapsed) / 2**20, 2),
        "utf8_output_mib_per_second": round(sum(state["offsets"].values()) / max(0.01, elapsed) / 2**20, 2),
        "assembly_seconds": elapsed, "total_workflow_seconds": round(time.time() - state["workflow_started_at"], 2),
        "workers": workers, "benchmark": benchmark_result,
        "integrity": state["integrity"], "sha256": state["checksums"], "model_requests": 0,
    })
    (output / "README.md").write_text(
        f"# {VERSION}\n\n"
        "This independent local draft contains the available original correction blocks in frozen PDF and page order. "
        "Section rows use existing heading and bookmark evidence. Two decoded newlines separate original blocks. "
        "Quality flags, gaps, and incomplete or uncertain sections are recorded in the companion files. "
        "Structural checks preserve each source block exactly. Semantic validation and release clearance are pending.\n",
        encoding="utf-8",
    )
    for name in reversed(NAMES):
        target = output / name
        partial = output / (name + ".tmp")
        if not target.exists():
            partial.replace(target)
        elif partial.exists():
            raise FileExistsError(f"Unexpected duplicate output stream {name}")
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    with conn:
        state_write(conn, {"status": "COMPLETED"})
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    checksums = dict(state["checksums"])
    for name in ("dataset_statistics.json", "coverage_report.json", "export_checkpoint.sqlite", "README.md"):
        with (output / name).open("rb") as stream:
            checksums[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    checksums_path = output / "SHA256SUMS"
    temporary = checksums_path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.writelines(f"{digest}  {name}\n" for name, digest in checksums.items())
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(checksums_path)
    save_progress(output, "COMPLETED", totals, done, total_docs, total_pages, elapsed, size, workers=workers)
    print(json.dumps({"status": "COMPLETED", **totals, "size_bytes": size, "seconds": elapsed,
                      "sha256": checksums[NAMES[0]]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Display draft progress every five seconds")
    parser.add_argument("--workers", type=int, choices=range(1, 13), help="Reuse measured configuration on resume")
    args = parser.parse_args()
    if args.watch:
        path = DRAFT / "export_progress.json"
        while True:
            if path.is_file():
                print(path.read_text(encoding="utf-8"), flush=True)
                if json.loads(path.read_text(encoding="utf-8"))["status"] == "COMPLETED":
                    return
            time.sleep(5)
    else:
        export(DRAFT, FROZEN, args.workers, (2, 4, 8))
