import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from uzbek_corpus.pipeline import draft_section_export as draft


class TestDraftSectionExport(unittest.TestCase):
    def test_exact_source_blocks_and_gap_survive_jsonl_assembly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "result.json"
            frozen = root / "frozen.sqlite"
            source_text = "  O'zbekiston e\u0301 \\n\n\t"
            source_table = "| a | b |\n|---|---|\n| 9 | 7 |"
            artifact.write_bytes(draft.line_bytes({
                "sha256": "doc", "job_id": "job", "model": "qwen4-35b",
                "corrected": {"pages": [
                    {"page": 1, "blocks": [{"type": "heading", "text": "1.1. Kirish"},
                                           {"type": "paragraph", "text": source_text}]},
                    {"page": 2, "blocks": [{"type": "table", "text": source_table}],
                     "continues_from_previous": True},
                    {"page": 3, "blocks": []},
                    {"page": 4, "blocks": [{"type": "paragraph", "text": "  keyingi matn  "}]},
                ]},
                "flags": [{"page": 2, "reason": "EXISTING_TABLE_REVIEW"}],
            }))
            with sqlite3.connect(frozen) as inputs, sqlite3.connect(":memory:") as checkpoint:
                inputs.execute("""CREATE TABLE snapshot_pages (document_sha256,page,job_id,
                    output_path,correction_status,inference_model)""")
                inputs.executemany("INSERT INTO snapshot_pages VALUES (?,?,?,?,?,?)",
                                   [("doc", n, "job", str(artifact), "needs_recovery", None) for n in range(1, 5)])
                inputs.commit()
                doc = ("doc", "source", str(root / "missing.pdf"), 4, 4, 1)
                with patch.object(draft, "_WORKER_DBS", (inputs, None, None)):
                    result = draft.assemble_document((1, doc, {}, {}))
                self.assertEqual(result[4]["missing_pages"], 1)
                self.assertEqual(result[4]["rows"], 2)
                self.assertEqual(json.loads(result[2][0][0])["text"],
                                 "1.1. Kirish\n\n" + source_text + "\n\n" + source_table)
                self.assertEqual(result[2][0][1]["quality_flags"], ["EXISTING_TABLE_REVIEW"])
                self.assertEqual(result[2][1][1]["incomplete_reasons"], ["GAP_BEFORE_SECTION_FRAGMENT"])
                paths = tuple(root / name for name in draft.NAMES)
                with paths[0].open("wb") as text, paths[1].open("wb") as prov, paths[2].open("wb") as pdf:
                    draft.write_document((text, prov, pdf), result, 0)
                checkpoint.executescript(draft.SCHEMA)
                checkpoint.execute("INSERT INTO documents VALUES (?,?,?,?,?)",
                                   (1, "doc", result[5], json.dumps(result[4]), "[]"))
                check, _ = draft.verify_streams(paths, checkpoint, [doc], frozen)
                self.assertEqual(check["checked_blocks"], 4)
                paths[0].write_bytes(paths[0].read_bytes().replace(b"keyingi", b"keyingo"))
                with self.assertRaisesRegex(ValueError, "Provenance mismatch"):
                    draft.verify_streams(paths, checkpoint, [doc], frozen)

    def test_verify_document_with_no_available_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frozen = root / "frozen.sqlite"
            doc = ("empty", "source", "empty.pdf", 1, 1, 1)
            paths = tuple(root / name for name in draft.NAMES)
            paths[0].touch()
            paths[1].touch()
            paths[2].write_bytes(draft.line_bytes({
                "document_sha256": "empty", "ordinal": 1, "rows": 0,
                "missing_or_unreadable": [{"page": 1, "reason": "NO_CORRECTED_TEXT"}],
            }))
            with sqlite3.connect(frozen) as source:
                source.execute("CREATE TABLE snapshot_pages (document_sha256,page)")
                source.execute("INSERT INTO snapshot_pages VALUES ('empty',1)")
            with sqlite3.connect(":memory:") as checkpoint:
                checkpoint.executescript(draft.SCHEMA)
                checkpoint.execute("INSERT INTO documents VALUES (1, ?, ?, ?, ?)",
                                   ("empty", draft.hashlib.sha256().hexdigest(), '{"rows":0}', "[]"))
                integrity, _ = draft.verify_streams(paths, checkpoint, [doc], frozen)
            self.assertTrue(integrity["passed"])
            self.assertEqual(integrity["checked_pdfs"], 1)
