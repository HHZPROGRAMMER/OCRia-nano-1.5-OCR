"""Deterministic integration tests for Dataset Versioning, Model Lineage, Releases, Comparison & Rollback."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from uzbek_corpus.pipeline.dataset_versioning import (
    bootstrap_versions_and_models,
    compare_dataset_releases,
    get_page_provenance,
    query_versioning_dashboard_metrics,
    record_configuration_event,
    register_dataset_release,
    rollback_dataset_release,
    sync_lineage_from_checkpoints,
    verify_historical_artifacts_incremental,
)
from uzbek_corpus.pipeline.milestone_exporter import (
    _resolve_doc_pages,
    assemble_milestone_document,
)
from uzbek_corpus.qwen_client import RequestFailure, classify_http_400
from uzbek_corpus.model_guard import UnauthorizedModelError, validate_outgoing_payload


class TestDatasetVersioning(unittest.TestCase):
    def test_lineage_backfill_multimodel_unknown_release_compare_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            reg_dir = tdir / "version_registry"
            reg_db = reg_dir / "dataset_registry.sqlite"
            rel_dir = tdir / "releases"
            main_db = tdir / "main.sqlite"
            qual_db = tdir / "qual.sqlite"
            src_rec_dir = tdir / "source_verified_v2"
            src_rec_dir.mkdir(parents=True)

            # 1. Create synthetic production checkpoint with Qwen, ZehnMind V4.1, and ambiguous UNKNOWN jobs
            with sqlite3.connect(str(main_db)) as mc:
                mc.execute("""
                    CREATE TABLE correction_jobs (
                        job_id TEXT PRIMARY KEY, document_sha256 TEXT, source TEXT,
                        page_ids TEXT, status TEXT, output_path TEXT, error TEXT, updated_at TEXT
                    )
                """)
                mc.executemany(
                    "INSERT INTO correction_jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        ("job_qwen", "docA", "ZiyoNET", "[1, 2]", "needs_recovery", "/tmp/nonexistent_q.json", None, "2026-12-19 10:00:00"),
                        ("job_zm", "docB", "ZiyoNET", "[1, 2, 3]", "processed", "/tmp/nonexistent_z.json", None, "2026-12-21 12:30:00"),
                        ("job_ambig", "docC", "ZiyoNET", "[1]", "needs_recovery", "/tmp/nonexistent_u.json", None, "2026-12-21 07:00:00"),
                        ("job_preflag", "docD", "ZiyoNET", "[1]", "needs_recovery", None, "EMPTY_PAGE_VERIFICATION", "2026-12-17 05:00:00"),
                    ],
                )
                mc.commit()

            # 2. Create synthetic quality & adaptive thinking DB
            with sqlite3.connect(str(qual_db)) as qc:
                qc.execute("""
                    CREATE TABLE page_quality (
                        page_key TEXT PRIMARY KEY, document_sha256 TEXT, page INTEGER,
                        route TEXT, candidate_status TEXT, canonical_status TEXT,
                        source_verified INTEGER, candidate_path TEXT, content_sha256 TEXT, updated_at TEXT
                    )
                """)
                qc.execute("""
                    CREATE TABLE adaptive_thinking_events (
                        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp_utc TEXT, job_id TEXT, document_sha256 TEXT, page INTEGER,
                        task_type TEXT, model_id TEXT, decision TEXT, thinking_mode_used TEXT
                    )
                """)
                qc.execute(
                    "INSERT INTO page_quality VALUES ('job_qwen:1', 'docA', 1, 'DETERMINISTIC_FIX', 'structurally_valid', 'DETERMINISTICALLY_RESOLVED', 0, '/tmp/c.json', 'hashA1', '2026-12-21 13:00:00')"
                )
                qc.execute(
                    "INSERT INTO adaptive_thinking_events (timestamp_utc, job_id, document_sha256, page, task_type, model_id, decision, thinking_mode_used) VALUES ('2026-12-21T14:00:00Z', 'job_qwen', 'docA', 1, 'formula_recovery', 'zehnmind-26b-v41', 'VISION_RECOVERY', 'structured_adjudication_prompt')"
                )
                qc.commit()

            # 3. Create synthetic ZehnMind V4.1 Vision recovery artifact on Qwen primary page (docA, p.1)
            (src_rec_dir / "page_1_recovered.json").write_text(
                json.dumps({
                    "job_id": "job_qwen",
                    "document_sha256": "docA",
                    "page": 1,
                    "physical_pdf_page": 1,
                    "method": "zehnmind_v41_vision_300dpi",
                    "inference_model_id": "zehnmind-26b-v41",
                    "status": "SOURCE_VERIFIED",
                    "page_obj": {"page": 1, "blocks": [{"type": "paragraph", "text": "Restored cleanly."}]},
                    "usage": {"input_tokens": 500, "output_tokens": 120},
                }),
                encoding="utf-8",
            )

            # 4. Run bootstrap + sync TWICE (verify idempotency & zero duplicate pages!)
            bootstrap_versions_and_models(db_path=reg_db, registry_dir=reg_dir)
            s1 = sync_lineage_from_checkpoints(
                main_db=main_db, quality_db=qual_db, registry_db=reg_db,
                source_recovery_dir=src_rec_dir, verify_sample_size=0,
            )
            s2 = sync_lineage_from_checkpoints(
                main_db=main_db, quality_db=qual_db, registry_db=reg_db,
                source_recovery_dir=src_rec_dir, verify_sample_size=0,
            )

            pm = s2["summary"]["mutually_exclusive_primary_models"]
            rc = s2["summary"]["overlapping_recovery_contributions"]
            self.assertEqual(s2["summary"]["total_registered_unique_pages"], 6)
            self.assertEqual(pm["qwen4_35b"], 2)
            self.assertEqual(pm["zehnmind_26b_v41"], 3)
            self.assertEqual(pm["unknown"], 1)  # ambiguous window never fabricated!
            self.assertEqual(rc["deterministic_recovery_pages"], 1)
            self.assertEqual(rc["thinking_assisted_pages"], 1)
            self.assertEqual(rc["vision_recovery_pages"], 1)
            self.assertEqual(rc["multiple_model_contribution_pages"], 1)  # Qwen primary + ZehnMind V4.1 recovery!

            # 5. Per-page provenance preserves Qwen4-35B primary AND ZehnMind V4.1 recovery history!
            p_docA = get_page_provenance("docA", 1, registry_db=reg_db)
            self.assertEqual(p_docA["primary_correction"]["model_id"], "qwen4-35b")
            self.assertTrue(p_docA["multiple_model_contribution"])
            self.assertEqual(p_docA["quality_status"], "SOURCE_VERIFIED")
            stages = [e["stage"] for e in p_docA["recovery_history"]]
            self.assertIn("adaptive_thinking", stages)
            self.assertIn("vision_recovery", stages)

            p_docC = get_page_provenance("docC", 1, registry_db=reg_db)
            self.assertEqual(p_docC["primary_correction"]["model_id"], "UNKNOWN")
            self.assertEqual(p_docC["primary_correction"]["provenance_status"], "UNKNOWN")

            # 6. Runtime concurrency event does NOT create a dataset release
            cfg_id = record_configuration_event("CONCURRENCY_ADJUSTED", {"max_text_concurrency": 32}, db_path=reg_db, registry_dir=reg_dir)
            self.assertTrue(cfg_id.startswith("CFGEVT-"))

            # 7. Immutable semantic dataset releases CPT-v1.0.0 -> CPT-v1.0.1 + comparison + rollback
            j1 = tdir / "uzbek_corpus_1m.jsonl"
            j1.write_text('{"text":"Section 1\\n\\nBody A"}\n{"text":"Section 2\\n\\nBody B"}\n', encoding="utf-8")
            m1 = register_dataset_release(
                release_id="CPT-v1.0.0",
                jsonl_path=j1,
                sections_meta=[
                    {"section_id": "sec_1", "content_sha256": "h1", "document_sha256": "docA", "pages": [1], "token_count": 100, "primary_models": ["qwen4-35b"]},
                    {"section_id": "sec_2", "content_sha256": "h2", "document_sha256": "docB", "pages": [1, 2], "token_count": 200, "primary_models": ["zehnmind-26b-v41"]},
                ],
                unique_exported_pages=3,
                fully_exported_pages=3,
                training_tokens=300,
                releases_dir=rel_dir,
                registry_db=reg_db,
                registry_dir=reg_dir,
            )
            self.assertEqual(m1["logical_sections"], 2)
            self.assertTrue((rel_dir / "CPT-v1.0.0" / "SHA256SUMS").is_file())

            # Attempting to overwrite CPT-v1.0.0 MUST fail (immutable!)
            with self.assertRaises(RuntimeError):
                register_dataset_release(
                    release_id="CPT-v1.0.0", jsonl_path=j1, sections_meta=[],
                    releases_dir=rel_dir, registry_db=reg_db, registry_dir=reg_dir,
                )

            # Publish CPT-v1.0.1 (modifies sec_1, keeps sec_2, adds sec_3)
            j2 = tdir / "uzbek_corpus_1m_v101.jsonl"
            j2.write_text('{"text":"Section 1\\n\\nBody A fixed"}\n{"text":"Section 2\\n\\nBody B"}\n{"text":"Section 3\\n\\nBody C"}\n', encoding="utf-8")
            register_dataset_release(
                release_id="CPT-v1.0.1",
                parent_release_id="CPT-v1.0.0",
                jsonl_path=j2,
                sections_meta=[
                    {"section_id": "sec_1", "content_sha256": "h1_fixed", "document_sha256": "docA", "pages": [1], "token_count": 110, "primary_models": ["qwen4-35b"]},
                    {"section_id": "sec_2", "content_sha256": "h2", "document_sha256": "docB", "pages": [1, 2], "token_count": 200, "primary_models": ["zehnmind-26b-v41"]},
                    {"section_id": "sec_3", "content_sha256": "h3", "document_sha256": "docB", "pages": [3], "token_count": 150, "primary_models": ["zehnmind-26b-v41"]},
                ],
                unique_exported_pages=4,
                fully_exported_pages=4,
                training_tokens=460,
                releases_dir=rel_dir,
                registry_db=reg_db,
                registry_dir=reg_dir,
            )

            diff = compare_dataset_releases("CPT-v1.0.0", "CPT-v1.0.1", registry_db=reg_db)
            self.assertEqual(diff["added_sections"], 1)
            self.assertEqual(diff["modified_sections"], 1)
            self.assertEqual(diff["removed_sections"], 0)
            self.assertEqual(diff["unchanged_sections"], 1)
            self.assertEqual(diff["added_unique_pages"], 1)
            self.assertEqual(diff["token_count_delta"], 160)

            rb = rollback_dataset_release("CPT-v1.0.0", registry_db=reg_db, registry_dir=reg_dir)
            self.assertEqual(rb["active_release_id"], "CPT-v1.0.0")
            self.assertEqual(rb["rolled_back_from"], "CPT-v1.0.1")

            dash = query_versioning_dashboard_metrics(registry_db=reg_db)
            self.assertTrue(dash["available"])
            self.assertEqual(dash["latest_release"]["release_id"], "CPT-v1.0.1")
            self.assertEqual(dash["version_comparison"]["modified_sections"], 1)

    def test_incremental_historical_artifact_verification_all_confidence_levels(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            reg_dir = tdir / "version_registry"
            reg_db = reg_dir / "dataset_registry.sqlite"
            main_db = tdir / "main.sqlite"
            qual_db = tdir / "qual.sqlite"
            src_rec_dir = tdir / "src_rec"
            src_rec_dir.mkdir(parents=True)

            # Create real on-disk artifacts covering all 4 confidence classes:
            # 1. Exact Qwen artifact (raw_full.json confirms qwen4-35b)
            j1_dir = tdir / "out" / "j1"
            (j1_dir / "attempt_1").mkdir(parents=True)
            j1_res = j1_dir / "result.json"
            j1_res.write_text(json.dumps({"job_id": "j1", "corrected": {"pages": [{"page": 1, "blocks": []}]}}), encoding="utf-8")
            (j1_dir / "attempt_1" / "raw_full.json").write_text(json.dumps({"model": "qwen4-35b"}), encoding="utf-8")

            # 2. Exact ZehnMind V4.1 artifact (result.json + raw_full.json both confirm zehnmind-26b-v41)
            j2_dir = tdir / "out" / "j2"
            (j2_dir / "attempt_1").mkdir(parents=True)
            j2_res = j2_dir / "result.json"
            j2_res.write_text(json.dumps({"job_id": "j2", "inference_model_id": "zehnmind-26b-v41"}), encoding="utf-8")
            (j2_dir / "attempt_1" / "raw_full.json").write_text(json.dumps({"model": "zehnmind-26b-v41"}), encoding="utf-8")

            # 3. Conflicting evidence artifact (result.json says zehnmind-26b-v41, raw_full.json says qwen4-35b)
            j3_dir = tdir / "out" / "j3"
            (j3_dir / "attempt_1").mkdir(parents=True)
            j3_res = j3_dir / "result.json"
            j3_res.write_text(json.dumps({"job_id": "j3", "inference_model_id": "zehnmind-26b-v41"}), encoding="utf-8")
            (j3_dir / "attempt_1" / "raw_full.json").write_text(json.dumps({"model": "qwen4-35b"}), encoding="utf-8")

            # 4. Missing/ambiguous artifact (no model evidence anywhere & ambiguous timestamp -> UNKNOWN)
            j4_res = tdir / "out" / "j4_missing" / "result.json"

            with sqlite3.connect(str(main_db)) as mc:
                mc.execute("""
                    CREATE TABLE correction_jobs (
                        job_id TEXT PRIMARY KEY, document_sha256 TEXT, source TEXT,
                        page_ids TEXT, status TEXT, output_path TEXT, error TEXT, updated_at TEXT
                    )
                """)
                mc.executemany(
                    "INSERT INTO correction_jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        ("j1", "doc1", "ZiyoNET", "[1, 2]", "needs_recovery", str(j1_res), None, "2026-12-19 10:00:00"),
                        ("j2", "doc2", "ZiyoNET", "[1]", "processed", str(j2_res), None, "2026-12-21 13:00:00"),
                        ("j3", "doc3", "ZiyoNET", "[1]", "needs_recovery", str(j3_res), None, "2026-12-21 13:05:00"),
                        ("j4", "doc4", "ZiyoNET", "[1]", "needs_recovery", str(j4_res), None, "2026-12-21 07:00:00"),
                    ],
                )
                mc.commit()
            with sqlite3.connect(str(qual_db)) as qc:
                qc.execute("CREATE TABLE page_quality (page_key TEXT PRIMARY KEY, document_sha256 TEXT, page INTEGER, route TEXT, candidate_status TEXT, canonical_status TEXT, source_verified INTEGER, candidate_path TEXT, content_sha256 TEXT, updated_at TEXT)")
                qc.commit()

            bootstrap_versions_and_models(db_path=reg_db, registry_dir=reg_dir)
            sync_lineage_from_checkpoints(main_db=main_db, quality_db=qual_db, registry_db=reg_db, source_recovery_dir=src_rec_dir, verify_sample_size=0)

            res = verify_historical_artifacts_incremental(registry_db=reg_db, batch_jobs=100, sleep_per_100=0.0)
            pc = res["summary"]["provenance_confidence"]
            self.assertEqual(pc["EXACTLY_VERIFIED"], 3)  # doc1 (2 pages) + doc2 (1 page)
            self.assertEqual(pc["CONFLICTING_EVIDENCE"], 1)  # doc3
            self.assertEqual(pc["UNKNOWN"], 1)  # doc4
            self.assertEqual(pc["TIMELINE_INFERRED"], 0)

    def test_milestone_exporter_selects_latest_recovery_candidate_and_registers_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            reg_dir = tdir / "version_registry"
            reg_db = reg_dir / "dataset_registry.sqlite"
            rel_dir = tdir / "releases"
            qual_db = tdir / "qual.sqlite"
            bootstrap_versions_and_models(db_path=reg_db, registry_dir=reg_dir)

            # Outdated primary Qwen output containing corrupted scientific formula on p.1, clean p.2, bad p.3
            primary_json = tdir / "primary_result.json"
            primary_json.write_text(
                json.dumps({
                    "job_id": "docX:0",
                    "inference_model_id": "qwen4-35b",
                    "corrected": {
                        "pages": [
                            {
                                "page": 1,
                                "blocks": [
                                    {"type": "heading", "text": "1.1. Gaz qonunlari"},
                                    {"type": "paragraph", "text": "Kislorodning gaz doimiysi: Ro = \\frac{2}{32} = 8314 J/kg."},
                                ],
                                "continues_from_previous": False,
                                "continues_to_next": True,
                            },
                            {
                                "page": 2,
                                "blocks": [
                                    {"type": "paragraph", "text": "Bu qiymat termodinamik hisoblashlarda keng qoʻllaniladi."},
                                ],
                                "continues_from_previous": True,
                                "continues_to_next": False,
                            },
                            {
                                "page": 3,
                                "blocks": [
                                    {"type": "heading", "text": "1.2. Buzilgan boʻlim"},
                                    {"type": "paragraph", "text": "Buzilgan matn \ufffd\ufffd\ufffd"},
                                ],
                                "continues_from_previous": False,
                                "continues_to_next": False,
                            },
                        ]
                    },
                }),
                encoding="utf-8",
            )

            # Source-verified ZehnMind V4.1 recovery candidate for page 1 (fixes corrupted formula!)
            rec_json = tdir / "page_1_recovered.json"
            rec_json.write_text(
                json.dumps({
                    "job_id": "docX:0",
                    "document_sha256": "docX",
                    "page": 1,
                    "method": "zehnmind_v41_vision_300dpi",
                    "inference_model_id": "zehnmind-26b-v41",
                    "status": "SOURCE_VERIFIED",
                    "page_obj": {
                        "page": 1,
                        "blocks": [
                            {"type": "heading", "text": "1.1. Gaz qonunlari"},
                            {"type": "paragraph", "text": "Kislorodning gaz doimiysi: $R_{O_2} = \\frac{8314}{32} = 260\\ \\text{J/(kg}\\cdot\\text{K)}$."},
                        ],
                        "continues_from_previous": False,
                        "continues_to_next": True,
                    },
                }),
                encoding="utf-8",
            )

            with sqlite3.connect(str(qual_db)) as qc:
                qc.execute("""
                    CREATE TABLE page_quality (
                        page_key TEXT PRIMARY KEY, job_id TEXT, document_sha256 TEXT, page INTEGER,
                        route TEXT, candidate_status TEXT, canonical_status TEXT,
                        source_verified INTEGER, candidate_path TEXT, remaining_reasons_json TEXT,
                        content_sha256 TEXT, updated_at TEXT
                    )
                """)
                qc.executemany(
                    "INSERT INTO page_quality VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        ("docX:0:1", "docX:0", "docX", 1, "VISION_RECOVERY", "source_verified", "SOURCE_VERIFIED", 1, str(rec_json), "[]", "h1", "2026-12-22 05:00:00"),
                        ("docX:0:2", "docX:0", "docX", 2, "DETERMINISTIC_FIX", "structurally_valid", "DETERMINISTICALLY_RESOLVED", 0, None, "[]", "h2", "2026-12-22 05:00:00"),
                        ("docX:0:3", "docX:0", "docX", 3, "VISION_RECOVERY", "quarantined", "QUARANTINED", 0, None, '["REPLACEMENT_CHARACTER"]', "h3", "2026-12-22 05:00:00"),
                    ],
                )
                qc.commit()

            snap_pages = [
                {"job_id": "docX:0", "page": p, "source": "ZiyoNET", "pdf_path": "", "ocr_json_path": "", "output_path": str(primary_json)}
                for p in (1, 2, 3)
            ]
            with sqlite3.connect(str(qual_db)) as qc:
                approved, skipped, quar, pstats = _resolve_doc_pages(
                    "docX", snap_pages, {}, qc
                )

            self.assertEqual(len(approved), 2)
            self.assertEqual(len(quar), 1)
            self.assertIn(3, skipped)
            # Page 1 MUST come from the latest approved source_verified_v2 candidate, NOT outdated primary!
            p1 = next(p for p in approved if p["page"] == 1)
            self.assertIn("8314", p1["blocks"][1]["text"])
            self.assertNotIn("\\frac{2}{32}", p1["blocks"][1]["text"])
            self.assertEqual(p1["inference_model"], "zehnmind-26b-v41")
            self.assertEqual(p1["primary_model"], "qwen4-35b")

            # A quarantined following page cannot silently close this section.
            accepted, deferred, quar_secs, _ = assemble_milestone_document(
                {"sha256": "docX", "document_sha256": "docX", "source": "ZiyoNET", "pdf_path": ""},
                approved,
                doc_complete_in_snapshot=True,
                all_snapshot_page_nums={1, 2, 3},
                skipped_page_reasons=skipped,
                use_pdf_outline=False,
            )
            self.assertEqual(accepted, [])
            self.assertIn("UNVERIFIED_SECTION_END:page_3", deferred[0]["defer_reasons"])

            # The same text forms a complete section when the source ends on page 2.
            accepted, _, _, _ = assemble_milestone_document(
                {"sha256": "docX", "source": "ZiyoNET", "pdf_path": ""},
                approved, doc_complete_in_snapshot=True, all_snapshot_page_nums={1, 2},
                skipped_page_reasons={}, use_pdf_outline=False,
            )
            self.assertEqual(len(accepted), 1)
            sec_text = accepted[0]["text"]
            self.assertIn("1.1. Gaz qonunlari", sec_text)
            self.assertIn("termodinamik hisoblashlarda", sec_text)
            self.assertNotIn("\ufffd", sec_text)

            out_jsonl = tdir / "cpt_v100.jsonl"
            out_jsonl.write_text(json.dumps({"text": sec_text}, ensure_ascii=False) + "\n", encoding="utf-8")
            manifest = register_dataset_release(
                release_id="CPT-v1.0.0",
                jsonl_path=out_jsonl,
                sections_meta=[{
                    "section_id": "docX:sec_0",
                    "content_sha256": "abc123",
                    "document_sha256": "docX",
                    "pages": [1, 2],
                    "token_count": 42,
                    "primary_models": ["qwen4-35b", "zehnmind-26b-v41"],
                }],
                unique_exported_pages=2,
                fully_exported_pages=2,
                training_tokens=42,
                releases_dir=rel_dir,
                registry_db=reg_db,
                registry_dir=reg_dir,
            )
            self.assertEqual(manifest["jsonl_rows"], 1)
            self.assertEqual(manifest["logical_sections"], 1)
            self.assertTrue((rel_dir / "CPT-v1.0.0" / "SHA256SUMS").is_file())

    def test_watchdog_error_classification_and_fail_closed_policy(self):
        # Blocked models MUST raise UnauthorizedModelError locally before any HTTP call
        with self.assertRaises(UnauthorizedModelError):
            validate_outgoing_payload({"model": "qwen4-35b"}, allowed_model_id="zehnmind-26b-v41")
        with self.assertRaises(UnauthorizedModelError):
            validate_outgoing_payload({"model": "zehnmind-26b-v4"}, allowed_model_id="zehnmind-26b-v41")
        self.assertEqual(
            validate_outgoing_payload({"model": "zehnmind-26b-v41"}, allowed_model_id="zehnmind-26b-v41")["model"],
            "zehnmind-26b-v41",
        )
        # HTTP 400 config errors are fatal auth_config; context length errors are splitable bad_request
        cfg_err = classify_http_400("invalid_api_key provided")
        self.assertTrue(cfg_err.fatal)
        self.assertEqual(cfg_err.category, "auth_config")
        ctx_err = classify_http_400("maximum context length exceeded")
        self.assertFalse(ctx_err.fatal)
        self.assertTrue(ctx_err.split)
        # RequestFailure transient outage does not consume job attempt
        tr_err = RequestFailure("HTTP_503", category="transient", consume_attempt=False, http_status=503)
        self.assertFalse(tr_err.consume_attempt)
        self.assertFalse(tr_err.fatal)


if __name__ == "__main__":
    unittest.main()
