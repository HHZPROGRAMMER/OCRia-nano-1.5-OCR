"""Pair the milestone files with the SQLite transaction that produced them."""

import hashlib
import json
import os
import sqlite3
from collections import Counter
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path


def reconcile_staging(conn, text_path, manifest_path, *, strict=False):
    """Check exact identity, bytes, provenance and frozen physical-page membership.

    The legacy files are evidence. A match to the old checkpoint does not
    approve a section under newer assembly rules.
    """
    expected = {
        index: (row_id, digest)
        for index, row_id, digest in conn.execute(
            "SELECT row_index, row_id, text_sha256 FROM exported_section_hashes"
        )
    }
    identities = {}
    committed = set()
    counts = Counter()

    @lru_cache(maxsize=64)
    def frozen_pages(doc):
        return {page for page, in conn.execute(
            "SELECT page FROM snapshot_pages WHERE document_sha256=?", (doc,)
        )}

    with text_path.open(encoding="utf-8") as texts, manifest_path.open(encoding="utf-8") as manifest:
        for index, (text_line, manifest_line) in enumerate(zip_longest(texts, manifest), 1):
            if text_line is None or manifest_line is None:
                raise ValueError(f"Staging streams have different lengths at record {index}")
            text = json.loads(text_line)
            prov = json.loads(manifest_line)
            row_id, digest = prov["row_id"], prov["text_sha256"]
            ordinal = prov["row_index"]
            doc, pages = prov["document_sha256"], prov["page_ids"]
            if (set(text) != {"text"} or not isinstance(text["text"], str)
                    or hashlib.sha256(text["text"].encode()).hexdigest() != digest
                    or not isinstance(ordinal, int) or ordinal < 1
                    or not pages or pages != sorted(set(pages))
                    or prov.get("section_id", row_id) != row_id):
                raise ValueError(f"Invalid paired staging record {index}")
            identity = (ordinal, digest, doc, tuple(pages))
            counts["records"] += 1
            if row_id in identities:
                if identities[row_id] != identity or strict:
                    raise ValueError(f"Conflicting or repeated section ID at record {index}")
                counts["repeated_records"] += 1
                continue
            identities[row_id] = identity
            if not frozen_pages(doc).issuperset(pages):
                raise ValueError(f"Section outside frozen snapshot at record {index}")
            if expected.get(ordinal) == (row_id, digest):
                if ordinal in committed or (strict and ordinal != index):
                    raise ValueError(f"Unexpected section order at record {index}")
                committed.add(ordinal)
                counts["checkpoint_rows"] += 1
                counts["checkpoint_tokens"] += prov.get("training_tokens") or 0
            elif ordinal not in expected and not strict:
                counts["uncommitted_rows"] += 1
            else:
                raise ValueError(f"Section conflicts with checkpoint at record {index}")
    if len(committed) != len(expected):
        raise ValueError(f"Staging is missing {len(expected) - len(committed)} checkpoint rows")
    return dict(counts)


def prepare_streams(paths, state, *, has_committed_docs):
    """Roll back only uncommitted tails in the active generation."""
    for name, path in paths.items():
        committed = state.get(name)
        if committed is None and has_committed_docs:
            raise ValueError("Legacy checkpoint has no stream offsets. Use a repaired generation.")
        size = int(committed or 0)
        if not path.exists():
            if size:
                raise ValueError(f"Missing committed stream {path.name}")
            continue
        if path.stat().st_size < size:
            raise ValueError(f"Committed stream is short: {path.name}")
        if path.stat().st_size > size:
            with path.open("r+b") as stream:
                stream.truncate(size)
                os.fsync(stream.fileno())


def sync_streams(paths, streams):
    """Make file bytes durable before their offsets and row IDs commit in SQLite."""
    offsets = {}
    for key, stream in zip(paths, streams, strict=True):
        stream.flush()
        os.fsync(stream.fileno())
        offsets[key] = os.fstat(stream.fileno()).st_size
    directory = os.open(next(iter(paths.values())).parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return offsets


def attach_frozen_membership(conn, source: Path):
    """Point staging at the original frozen rows in place over a read-only URI."""
    conn.execute("ATTACH DATABASE ? AS frozen", (source.resolve().as_uri() + "?mode=ro",))
    conn.execute("""CREATE TEMP VIEW snapshot_pages AS
        SELECT p.* FROM frozen.snapshot_pages p
        WHERE p.document_sha256 IN (SELECT document_sha256 FROM main.snapshot_docs)""")


def copy_frozen_membership(conn, source: Path, *, documents=()):
    """Seed document progress while the physical membership stays in the original DB."""
    attach_frozen_membership(conn, source)
    try:
        with conn:
            state = dict(conn.execute("SELECT key,value FROM frozen.milestone_state"))
            if state.get("snapshot_status") != "FROZEN":
                raise ValueError("Source checkpoint is not frozen")
            conn.execute("CREATE TEMP TABLE chosen_docs (sha TEXT PRIMARY KEY)")
            if documents:
                conn.executemany("INSERT INTO chosen_docs VALUES (?)", ((doc,) for doc in documents))
            else:
                conn.execute("INSERT INTO chosen_docs SELECT document_sha256 FROM frozen.snapshot_docs")
            doc_fields = ("document_sha256,source,pdf_path,total_doc_jobs,snapshot_doc_jobs,"
                          "total_doc_pages,snapshot_doc_pages,doc_complete_in_snapshot")
            conn.execute(f"INSERT INTO snapshot_docs ({doc_fields}) SELECT {doc_fields} FROM frozen.snapshot_docs "
                         "WHERE document_sha256 IN (SELECT sha FROM chosen_docs)")
            doc_count, page_count = conn.execute("SELECT COUNT(*),sum(snapshot_doc_pages) FROM snapshot_docs").fetchone()
            wanted = len(documents) if documents else int(state["snapshot_documents"])
            if not page_count or doc_count != wanted or (
                not documents and page_count != int(state["snapshot_corrected_pages"])
            ):
                raise ValueError("Frozen snapshot membership totals do not match")
            conn.executemany("INSERT INTO milestone_state VALUES (?,?)", {
                "snapshot_status": "FROZEN", "snapshot_corrected_pages": str(page_count),
                "snapshot_documents": str(doc_count), "frozen_from": str(source.resolve()),
                "milestone_triggered_at_utc": state.get("milestone_triggered_at_utc", ""),
                "processing_revision": "SEC-v1.1",
                "frozen_membership_mode": "ATTACHED_READ_ONLY",
            }.items())
    finally:
        conn.execute("DROP TABLE IF EXISTS temp.chosen_docs")
