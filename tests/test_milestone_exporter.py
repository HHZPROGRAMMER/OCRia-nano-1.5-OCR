"""Offline unit tests for automatic 1M-page milestone dataset export pipeline."""

import json
import hashlib
import sqlite3
import tempfile
import unittest
from pathlib import Path

from uzbek_corpus.pipeline.milestone_exporter import (
    _verify_jsonl_integrity,
    assemble_milestone_document,
    count_unique_corrected_pages_fast,
    freeze_milestone_snapshot,
    init_milestone_db,
    publish_reviewed_milestone,
)
from uzbek_corpus.pipeline.milestone_staging import copy_frozen_membership, prepare_streams, reconcile_staging


class TestMilestoneExporter(unittest.TestCase):
    def test_publication_rejects_incomplete_full_generation_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            (stage / "staging_report.json").write_text(json.dumps({
                "integrity": {"passed": True}, "TOTAL_JSONL_ROWS": 1,
            }))
            review = stage / "source_review.json"
            review.write_text(json.dumps({"source_sections_reviewed": 30, "checks": {"tables": True}}))
            with self.assertRaisesRegex(ValueError, "source and integrity review is incomplete"):
                publish_reviewed_milestone(stage, review)

    def test_incremental_activation_keeps_prior_generation_on_failure(self):
        from unittest.mock import patch
        from uzbek_corpus.pipeline.milestone_reconcile import active_generation, activate_generation

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            anchor = root / "stage"
            anchor.mkdir()
            successor = root / "stage-update-1"
            successor.mkdir()
            report = {"dataset_sha256": "data", "provenance_sha256": "provenance"}
            (successor / "normalization_report.json").write_text(json.dumps(report))
            self.assertEqual(active_generation(anchor), anchor)
            outcome = {"integrity": {"passed": False}, "normalization": report,
                       "TOTAL_JSONL_ROWS": 1, "TOTAL_TRAINING_TOKENS": 3, "reassembled_documents": 1}
            with patch("uzbek_corpus.config.MILESTONE_1M_DIR", root):
                with self.assertRaisesRegex(ValueError, "unverified"):
                    activate_generation(anchor, anchor, successor, outcome)
                self.assertEqual(active_generation(anchor), anchor)
                outcome["integrity"]["passed"] = True
                activate_generation(anchor, anchor, successor, outcome)
                self.assertEqual(active_generation(anchor), successor)
                with self.assertRaisesRegex(ValueError, "active milestone changed"):
                    activate_generation(anchor, anchor, successor, outcome)
                self.assertTrue(anchor.exists())

    def test_repair_checkpoint_reads_frozen_membership_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "legacy.sqlite"
            conn = init_milestone_db(source)
            conn.executemany("INSERT INTO milestone_state VALUES (?,?)", [
                ("snapshot_status", "FROZEN"), ("snapshot_documents", "1"), ("snapshot_corrected_pages", "1"),
            ])
            conn.execute("""INSERT INTO snapshot_docs (document_sha256,source,pdf_path,total_doc_jobs,
                snapshot_doc_jobs,total_doc_pages,snapshot_doc_pages,doc_complete_in_snapshot,export_status)
                VALUES ('doc','source','pdf',1,1,1,1,1,'done')""")
            conn.execute("INSERT INTO snapshot_pages VALUES ('doc',1,'job','source','','','','processed',NULL,NULL,NULL,NULL)")
            conn.commit()
            stage = init_milestone_db(root / "stage.sqlite")
            copy_frozen_membership(stage, source)
            self.assertEqual(stage.execute("SELECT page FROM snapshot_pages").fetchall(), [(1,)])
            self.assertEqual(stage.execute("SELECT count(*) FROM main.snapshot_pages").fetchone(), (0,))
            self.assertEqual(stage.execute("SELECT export_status FROM snapshot_docs").fetchone(), ("pending",))
            self.assertEqual(conn.execute("SELECT export_status FROM snapshot_docs").fetchone(), ("done",))
            with self.assertRaises(sqlite3.OperationalError):
                stage.execute("DELETE FROM frozen.snapshot_pages")
            stage.close()
            conn.close()

    def test_uzbek_apostrophes_leave_quotation_code_and_math_intact(self):
        from uzbek_corpus.validators.text_normalizer import normalize_text

        text = '"O"zbekiston bo"lgan ko"chma ta\'sir"; $O\'rin + x^2$'
        self.assertEqual(normalize_text(text), '"Oʻzbekiston boʻlgan koʻchma taʼsir"; $O\'rin + x^2$')
        self.assertEqual(normalize_text('    print("O\'zbekiston")', block_type="code"),
                         '    print("O\'zbekiston")')

    def test_unicode_policy_distinguishes_tutuq_and_og_and_preserves_foreign_spans(self):
        from collections import Counter
        from uzbek_corpus.validators.text_normalizer import normalize_uzbek_apostrophes

        variants = "O'zbekiston O’zbekiston O‘zbekiston O\"zbekiston oʼquvchi G‛alaba g´oya bo_lgan ko`rsatkich"
        variants += " ma’lumot ta\"sir e‘tibor mas\"uliyat meʻmor moʻjiza mo’tabar gʹalaba g′oya g＇oya"
        protected = "O'Reilly doesn't edit `O'zbekiston`, $x′$, or https://x.example/O'zbekiston."
        protected += "\nconst label = \"ma'lumot\";\n{\"text\": \"O'zbekiston\"}\nРусский текст «цитата»."
        source = variants + "\n\n" + protected
        expected = "Oʻzbekiston Oʻzbekiston Oʻzbekiston Oʻzbekiston oʻquvchi Gʻalaba gʻoya boʻlgan koʻrsatkich"
        expected += " maʼlumot taʼsir eʼtibor masʼuliyat meʼmor moʼjiza moʼtabar gʻalaba gʻoya gʻoya"
        audit = Counter()
        result = normalize_uzbek_apostrophes(source, audit=audit)
        self.assertEqual(result, expected + "\n\n" + protected)
        self.assertEqual(normalize_uzbek_apostrophes(result), result)
        self.assertEqual(audit["apostrophe_corrections"], 19)
        self.assertGreater(audit["technical_punctuation_preserved"], 0)

    def test_unicode_gate_rejects_critical_codepoints_and_literal_artifacts(self):
        from collections import Counter
        from uzbek_corpus.pipeline.milestone_exporter import unicode_section_issues

        for text in ("Uzbek \ufffd", "\ue001", "\U000F0000", "test\x08", "Ã©Ã©"):
            self.assertIn("CRITICAL_UNICODE", unicode_section_issues(text, Counter()))
        self.assertIn("UNRESOLVED_UZBEK_APOSTROPHE", unicode_section_issues(
            "text", Counter(ambiguous_uzbek_apostrophes=1),
        ))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "training.jsonl"
            path.write_text(json.dumps({"text": r"section\n paragraph"}) + "\n", encoding="utf-8")
            self.assertEqual(_verify_jsonl_integrity(path, 1)["double_escaped_newline_rows"], 1)

    def test_reconcile_repeat_and_uncommitted_tail_without_changing_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = init_milestone_db(root / "export.sqlite")
            text = root / "text.jsonl"
            manifest = root / "manifest.jsonl"
            c.execute("INSERT INTO snapshot_pages VALUES ('doc',1,'job','source','','','','processed',NULL,NULL,NULL,NULL)")
            records = []
            for i in (1, 1, 2):
                row = f"Section {i}."
                digest = hashlib.sha256(row.encode()).hexdigest()
                records.append(({"text": row}, {
                    "row_index": i, "row_id": str(i), "text_sha256": digest,
                    "document_sha256": "doc", "page_ids": [1], "training_tokens": 4,
                }))
            digest = records[0][1]["text_sha256"]
            c.execute("INSERT INTO exported_section_hashes VALUES (?, '1', 1)", (digest,))
            text.write_text("".join(json.dumps(a) + "\n" for a, _ in records))
            manifest.write_text("".join(json.dumps(b) + "\n" for _, b in records))
            original = text.read_bytes()
            stats = reconcile_staging(c, text, manifest)
            self.assertEqual(stats, {"records": 3, "repeated_records": 1, "checkpoint_rows": 1,
                                     "checkpoint_tokens": 4, "uncommitted_rows": 1})
            self.assertEqual(text.read_bytes(), original)
            with self.assertRaisesRegex(ValueError, "repeated section"):
                reconcile_staging(c, text, manifest, strict=True)
            live = root / "active.jsonl"
            committed = original.splitlines(keepends=True)[0]
            live.write_bytes(original)
            for _ in range(2):
                prepare_streams({"stream": live}, {"stream": str(len(committed))}, has_committed_docs=True)
                self.assertEqual(live.read_bytes(), committed)
            with self.assertRaisesRegex(ValueError, "short"):
                prepare_streams({"stream": live}, {"stream": str(len(original))}, has_committed_docs=True)
            c.close()

    def test_source_regression_kennedy_and_page_21(self):
        from uzbek_corpus.pipeline.milestone_source import recover_native_gaps, repair_vector_table_breaks, source_key
        from uzbek_corpus.pipeline.source_quality_recovery import (
            _extract_native_pdf_mixed_layout_page,
            extract_native_pdf_tables_structured,
        )

        path = Path("/mnt/external_ssd/Uzbek_Pretraining_Corpus/Books/ZiyoNET/raw_pdf/ziyonet_154426.pdf")
        if not path.is_file():
            self.skipTest("Original regression PDF is unavailable")
        import pymupdf

        def source_page(n):
            tables = extract_native_pdf_tables_structured(path, n)
            blocks, _, ok = _extract_native_pdf_mixed_layout_page(str(path), n, tables, [])
            self.assertTrue(ok)
            return {"page": n, "blocks": blocks, "source_verified": True}

        pages = [source_page(n) for n in [47, 48, 49, 50]]
        repaired, unresolved = repair_vector_table_breaks(str(path), pages)
        self.assertFalse(unresolved)
        merged = [b for b in repaired[2]["blocks"] if b.get("source_end_page") == 50]
        self.assertEqual(len(merged), 1)
        with pymupdf.open(path) as pdf:
            original = pdf[48].find_tables().tables[-1].extract() + pdf[49].find_tables().tables[0].extract()
        measured = [line.strip("|").split("|") for line in merged[0]["text"].splitlines() if "---" not in line]
        self.assertEqual([[source_key(cell) for cell in row] for row in measured],
                         [[source_key(cell) for cell in row] for row in original])

        doc = {"sha256": "regression", "pdf_path": str(path), "source": "ZiyoNET"}
        accepted, _, _, _ = assemble_milestone_document(
            doc, pages, doc_complete_in_snapshot=False, all_snapshot_page_nums=set(range(47, 51)),
            skipped_page_reasons={46: "unresolved"},
        )
        methods = next(s for s in accepted if s["text"].startswith("2.3. Klinik"))
        self.assertEqual(methods["provenance"]["page_ids"], [47, 48, 49, 50])
        self.assertEqual(methods["text"].count("| Sinf |"), 1)
        self.assertIn("| IV sinf |", methods["text"])

        opts = {"doc_complete_in_snapshot": False, "all_snapshot_page_nums": set(range(16, 22))}
        page21 = source_page(21)
        _, deferred, _, _ = assemble_milestone_document(
            doc, [page21], skipped_page_reasons={20: "unresolved"}, **opts,
        )
        self.assertTrue(any("MISSING_PRECEDING_PAGE:20" in sec["defer_reasons"] for sec in deferred))
        repaired = recover_native_gaps(str(path), [source_page(16), page21], set(range(16, 22)))
        self.assertEqual([p["page"] for p in repaired], [17, 18, 19, 20])
        accepted, _, _, _ = assemble_milestone_document(
            doc, [*repaired, page21], skipped_page_reasons={}, **opts,
        )
        section = next(s for s in accepted if s["text"].startswith("1.2."))
        self.assertEqual(section["provenance"]["page_ids"], [17, 18, 19, 20, 21])
        self.assertNotIn("1.3.", section["text"])

    def test_logical_sections_cross_page_merge_math_tables_poetry_and_deferral(self):
        doc_meta = {
            "sha256": "abc123def456",
            "source": "ZiyoUz",
            "pdf_path": "",
        }
        pages = [
            {
                "page": 1,
                "blocks": [
                    {"type": "heading", "text": "1-BOB. Kirish"},
                    {"type": "heading", "text": "1.1. Sun'iy intellekt tushunchasi"},
                    {"type": "paragraph", "text": "[PARAGRAPH] O'zbekiston fan va ta'lim sohasida qulogʻiga kirmay"},
                ],
                "continues_from_previous": False,
                "continues_to_next": True,
                "source_tier": "quality_v2:structurally_valid",
                "candidate_ref": "/tmp/c1.json",
                "source_verified": True,
                "inference_model": "qwen4-35b",
            },
            {
                "page": 2,
                "blocks": [
                    {"type": "paragraph", "text": "qoldi, Karim faqat davom etdi."},
                    {"type": "formula", "text": "$$D=b^2-4ac$$"},
                    {"type": "table", "text": "| Namuna | Harorat | Natija |\n|---|---:|---:|\n| A | 25 °C | 12.5 |\n| B | 30 °C | 14.2 |"},
                    {"type": "heading", "text": "1.2. She'r va tugallanmagan bo'lim"},
                    {"type": "poetry", "text": "Birinchi misra,\nIkkinchi misra.\n\nUchinchi misra,\nTo'rtinchi misra."},
                    {"type": "paragraph", "text": "Bu bo'lim keyingi sahifaga o'tadi va tugamay"},
                ],
                "continues_from_previous": True,
                "continues_to_next": True,
                "source_tier": "quality_v2:structurally_valid",
                "candidate_ref": "/tmp/c2.json",
                "source_verified": True,
                "inference_model": "zehnmind-26b-v41",
            },
        ]

        # Simulate milestone boundary cutting through this document (page 3 not yet in snapshot)
        accepted, deferred, quarantined, stats = assemble_milestone_document(
            doc_meta,
            pages,
            doc_complete_in_snapshot=False,
            all_snapshot_page_nums={1, 2},
            skipped_page_reasons={},
            use_pdf_outline=False,
        )

        self.assertEqual(len(quarantined), 0)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(deferred), 1)

        sec1 = accepted[0]
        # Internal label stripped, cross-page sentence merged, Uzbek apostrophes normalized (U+02BB / U+02BC)
        self.assertNotIn("[PARAGRAPH]", sec1["text"])
        self.assertIn("Oʻzbekiston fan va taʼlim sohasida qulogʻiga kirmay qoldi, Karim faqat davom etdi.", sec1["text"])
        self.assertIn("$$D=b^2-4ac$$", sec1["text"])
        self.assertIn("| A | 25 °C | 12.5 |", sec1["text"])
        self.assertEqual(sec1["provenance"]["chapter"], "1-BOB. Kirish")
        self.assertEqual(sec1["provenance"]["section"], "1.1. Sunʼiy intellekt tushunchasi")
        self.assertEqual(sec1["provenance"]["inference_models"], ["qwen4-35b", "zehnmind-26b-v41"])
        self.assertEqual(sec1["provenance"]["formula_count"], 1)
        self.assertEqual(sec1["provenance"]["table_count"], 1)

        # Open trailing section deferred due to milestone boundary
        self.assertTrue(any("MILESTONE_BOUNDARY_INCOMPLETE_DOC" in r for r in deferred[0]["defer_reasons"]))

    def test_quarantine_corrupted_math_and_repetition_loops(self):
        doc_meta = {"sha256": "bad999", "source": "ZiyoNET", "pdf_path": ""}
        pages = [
            {
                "page": 1,
                "blocks": [
                    {"type": "heading", "text": "2.1. Buzilgan formula"},
                    {"type": "formula", "text": "$$\\frac{a+b}{c"},  # unbalanced braces & $$
                ],
                "continues_from_previous": False,
                "continues_to_next": False,
                "source_tier": "test",
                "inference_model": "zehnmind-26b-v41",
            }
        ]
        accepted, deferred, quarantined, _ = assemble_milestone_document(
            doc_meta,
            pages,
            doc_complete_in_snapshot=True,
            all_snapshot_page_nums={1},
            skipped_page_reasons={},
            use_pdf_outline=False,
        )
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(quarantined), 1)
        self.assertTrue(len(quarantined[0]["hard_errors"]) >= 1)

    def test_snapshot_deduplication_and_failed_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            main_db = Path(tmp) / "main.sqlite"
            exp_db = Path(tmp) / "export.sqlite"
            with sqlite3.connect(str(main_db)) as conn:
                conn.execute("""
                    CREATE TABLE correction_jobs (
                        job_id TEXT PRIMARY KEY,
                        document_sha256 TEXT,
                        source TEXT,
                        pdf_path TEXT,
                        ocr_json_path TEXT,
                        page_ids TEXT,
                        page_count INTEGER,
                        status TEXT,
                        attempts INTEGER,
                        output_path TEXT,
                        error TEXT
                    )
                """)
                conn.executemany(
                    "INSERT INTO correction_jobs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    [
                        ("j1", "docA", "ZiyoUz", "/p/a.pdf", "/o/a.json", "[1, 2]", 2, "processed", 1, "/out/j1.json", None),
                        # Duplicate page 2 in another job row must not inflate unique count
                        ("j2", "docA", "ZiyoUz", "/p/a.pdf", "/o/a.json", "[2, 3]", 2, "needs_recovery", 1, "/out/j2.json", None),
                        # Pending job in docA -> docA is NOT complete in snapshot
                        ("j3", "docA", "ZiyoUz", "/p/a.pdf", "/o/a.json", "[4, 5]", 2, "pending", 0, None, None),
                        # Failed job must be excluded
                        ("j4", "docB", "ZiyoUz", "/p/b.pdf", "/o/b.json", "[1]", 1, "failed", 3, "/out/j4.json", "HTTP_500"),
                        # Pre-flagged needs_recovery with NULL output_path must be excluded
                        ("j5", "docB", "ZiyoUz", "/p/b.pdf", "/o/b.json", "[2]", 1, "needs_recovery", 0, None, None),
                    ],
                )
                conn.commit()

            fast = count_unique_corrected_pages_fast(main_db)
            self.assertEqual(fast["corrected_jobs"], 2)

            mconn = init_milestone_db(exp_db)
            res = freeze_milestone_snapshot(
                mconn, main_db=main_db, milestone_target=100, force_below_milestone=True
            )
            # Only unique pages {1, 2, 3} of docA counted!
            self.assertEqual(res["snapshot_unique_pages"], 3)
            doc_row = mconn.execute(
                "SELECT doc_complete_in_snapshot, total_doc_pages, snapshot_doc_pages FROM snapshot_docs WHERE document_sha256='docA'"
            ).fetchone()
            self.assertEqual(doc_row, (0, 6, 3))
            mconn.close()

    def test_verify_jsonl_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "out.jsonl"
            p.write_text(
                json.dumps({"text": "1.1. Kirish\n\nBirinchi xatboshi.\n\nIkkinchi xatboshi."}, ensure_ascii=False) + "\n"
                + json.dumps({"text": "1.2. Formula\n\n$$\\neq \\nabla \\nu$$"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            rep = _verify_jsonl_integrity(p, expected_rows=2)
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["double_escaped_newline_rows"], 0)
            self.assertEqual(rep["duplicate_rows"], 0)

    def test_corpus_export_accounting_never_blindly_subtracts_1m_and_tracks_partial_pages(self):
        from uzbek_corpus.config import TOTAL_OCR_PAGES
        from uzbek_corpus.pipeline.monitor import _build_corpus_export_accounting

        # Case 1: Milestone reached (1,050,000 corrected) BEFORE export completes -> exported MUST be 0!
        acct_pre = _build_corpus_export_accounting(
            corrected_pages=1_050_000,
            quality_info={"available": True, "structurally_valid_pages": 400_000, "source_verified_pages": 500, "final_validated_pages": 0, "quarantined_pages": 5000, "remaining_api_recovery_pages": 10000},
            milestone_1m={
                "export_status": "EXPORTING_SECTIONS",
                "export_verified": False,
                "validated_pages": 820_000,
                "verified_exported_unique_pages": 0,
                "verified_fully_exported_pages": 0,
                "verified_partially_exported_pages": 0,
                "deferred_pages": 90_000,
                "quarantined_pages": 12_000,
                "completed_sections": 150_000,
                "jsonl_rows": 150_000,
                "training_tokens": 200_000_000,
                "jsonl_file_size_bytes": 500_000_000,
            },
        )
        self.assertEqual(acct_pre["total_corpus_pages"], TOTAL_OCR_PAGES)
        self.assertEqual(acct_pre["remaining_correction_pages"], TOTAL_OCR_PAGES - 1_050_000)
        self.assertEqual(acct_pre["unique_exported_pages"], 0)
        self.assertEqual(acct_pre["remaining_pages_to_export"], TOTAL_OCR_PAGES)
        self.assertEqual(acct_pre["corrected_but_not_exported_pages"], 1_050_000)

        # Case 2: Validated export completed with 742,100 unique exported pages (incl. 1,450 partial) — NEVER 1,000,000!
        acct_post = _build_corpus_export_accounting(
            corrected_pages=1_050_000,
            quality_info={"available": True, "structurally_valid_pages": 400_000, "source_verified_pages": 500, "final_validated_pages": 0, "quarantined_pages": 5000, "remaining_api_recovery_pages": 10000},
            milestone_1m={
                "export_status": "COMPLETED",
                "export_verified": True,
                "validated_pages": 820_000,
                "verified_exported_unique_pages": 742_100,
                "verified_fully_exported_pages": 740_650,
                "verified_partially_exported_pages": 1_450,
                "deferred_pages": 90_000,
                "quarantined_pages": 12_000,
                "completed_sections": 210_000,
                "jsonl_rows": 210_000,
                "training_tokens": 512_345_678,
                "jsonl_file_size_bytes": 2 * (1024**3),
            },
        )
        self.assertEqual(acct_post["total_corpus_pages"], TOTAL_OCR_PAGES)
        self.assertEqual(acct_post["unique_exported_pages"], 742_100)
        self.assertEqual(acct_post["fully_exported_pages"], 740_650)
        self.assertEqual(acct_post["partially_exported_pages"], 1_450)
        self.assertEqual(acct_post["corrected_but_not_exported_pages"], 1_050_000 - 742_100)
        self.assertEqual(acct_post["remaining_pages_to_export"], TOTAL_OCR_PAGES - 742_100)
        self.assertEqual(acct_post["exported_jsonl_rows"], 210_000)
        self.assertEqual(acct_post["actual_exported_training_tokens"], 512_345_678)

    def test_load_previously_exported_sections_prevents_duplicates(self):
        from uzbek_corpus.pipeline.milestone_exporter import load_previously_exported_sections

        with tempfile.TemporaryDirectory() as tmp:
            db_p = Path(tmp) / "export_checkpoint.sqlite"
            mconn = init_milestone_db(db_p)
            mconn.execute(
                "INSERT INTO exported_section_hashes (text_sha256, row_id, row_index) VALUES (?, ?, ?)",
                ("hash_abc", "row_001", 1),
            )
            mconn.commit()
            mconn.close()
            hashes, rids = load_previously_exported_sections(db_p)
            self.assertIn("hash_abc", hashes)
            self.assertIn("row_001", rids)


if __name__ == "__main__":
    unittest.main()
