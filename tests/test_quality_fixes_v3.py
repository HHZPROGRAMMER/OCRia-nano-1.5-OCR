"""Offline regression unit tests for Unicode, LaTeX AST, Tables, and 18-Class Block Classifier."""

import unittest

from uzbek_corpus.validators.block_classifier import classify_page_blocks
from uzbek_corpus.validators.quality_gate import evaluate_page_quality
from uzbek_corpus.validators.table_validator import validate_table_against_source
from uzbek_corpus.validators.text_normalizer import (
    decode_symbol_font_pua_simple,
    inspect_unicode_encoding,
    normalize_text,
    repair_hyphenated_linebreaks,
    validate_latex_formulas,
)


class TestQualityFixesV3(unittest.TestCase):
    def test_case_b_c_latex_ast_catches_all_corrupted_production_formulas(self):
        broken_samples = [
            r"\left( \frac 90 + \phi \right)",
            r"\left( \frac \phi \right)",
            r"2 \sin \left(45 \pm \frac \right)",
            r"sin \frac{BC}{OC} \frac{P}{P2} \frac{P}{P2}",
            r"Ptgo \quad Ptgφ",
            r"E o6 = \frac{\Delta P}{\Delta \theta}",
            r"E o6 = E o 1 - 2 mu o",
            r"\theta = \frac{\Delta V}{\Delta ez",
        ]
        for expr in broken_samples:
            with self.subTest(expr=expr):
                errs = validate_latex_formulas(expr, block_type="formula")
                self.assertTrue(len(errs) > 0, f"Expected errors for corrupted formula: {expr}")

        valid_samples = [
            r"$$\sin \varphi = \frac{P_1 - P_2}{P_1 + P_2}$$",
            r"$$P_1 = P_2 \operatorname{tg}^2\left(45^\circ + \frac{\varphi}{2}\right)$$",
            r"$Q = \frac{2\alpha}{r} = h_{\max}\cdot\gamma_b$",
        ]
        for expr in valid_samples:
            with self.subTest(expr=expr):
                self.assertEqual(validate_latex_formulas(expr, block_type="formula"), [])

    def test_symbol_font_pua_detection_and_safe_decoding(self):
        # Inline Symbol PUA without tall delimiters -> deterministically decodable
        inline = "Aylanaga urinma bo`lganda; \uf074 пр \uf03d Рtg \uf06a"
        decoded, cnt = decode_symbol_font_pua_simple(inline)
        self.assertEqual(cnt, 3)
        self.assertIn("τ", decoded)
        self.assertIn("=", decoded)
        self.assertIn("φ", decoded)

        # Tall 2D stacked Equation 3.0 PUA -> NEVER blindly decoded, flagged for visual recovery!
        tall = "\uf0e6 \uf06a \uf0f6 \uf0e7 45 \uf0b1 \uf0f7 \uf0e8 2 \uf0f8"
        dec_tall, cnt_tall = decode_symbol_font_pua_simple(tall)
        self.assertEqual(cnt_tall, 0)
        self.assertEqual(dec_tall, tall)
        u_info = inspect_unicode_encoding(tall)
        self.assertTrue(u_info["tall_math_pua_count"] >= 6)
        self.assertTrue(u_info["needs_visual_math_recovery"])

    def test_case_a_table_validator_catches_header_split_and_misplaced_notes(self):
        broken_p280 = (
            "| t/r | O'quvchilar o'zlashtirilishi lozim bo'lgan Topshiriqni Izoh |\n"
            "|---|---|---|\n"
            "| | o'quv materiallar yuzasidan topshiriqlar. | bajarish bo'yicha ko'rsatma |"
        )
        broken_p279 = (
            "| t/r | O'quvchilar o'zlashtirilishi lozim bo'lgan topshiriqlar | Topshiriqni bajarish bo'yicha ko'rsatma | Izoh |\n"
            "|---|---|---|---|\n"
            "| 1. | Quyidagi o'simlikning moslanish turini aniqlang. | | O'quvchilar guruh bilan hamkorlikda ishlang. |"
        )
        codes_280 = {i["code"] for i in validate_table_against_source(broken_p280)}
        codes_279 = {i["code"] for i in validate_table_against_source(broken_p279)}
        self.assertIn("MARKDOWN_TABLE_REVIEW", codes_280)
        self.assertIn("TABLE_MISPLACED_CELL_COLUMN", codes_279)

    def test_case_e_block_classifier_reclassifies_false_figure_headings(self):
        page = {
            "page": 77,
            "blocks": [
                {"type": "heading", "text": "11.6-rasm 11.7-rasm"},
                {"type": "heading", "text": "11.8-rasm. Bogʻlangan gruntlar uchun har xil kattalikdagi bosh kuchlanishlarni aniqlash"},
                {"type": "heading", "text": "4.1. Erkin yoki gravitatsion suv"},
                {"type": "heading", "text": "4-ILOVA"},
            ],
        }
        enriched, counts = classify_page_blocks(page)
        self.assertEqual(enriched[0]["structural_role"], "FIGURE_CAPTION")
        self.assertFalse(enriched[0]["is_section_boundary"])
        self.assertEqual(enriched[1]["structural_role"], "FIGURE_CAPTION")
        self.assertFalse(enriched[1]["is_section_boundary"])
        self.assertEqual(enriched[2]["structural_role"], "SECTION_HEADING")
        self.assertTrue(enriched[2]["is_section_boundary"])
        self.assertEqual(enriched[3]["structural_role"], "APPENDIX_HEADING")
        self.assertTrue(enriched[3]["is_section_boundary"])
        self.assertEqual(counts["false_headings_corrected"], 2)

    def test_uzbek_apostrophes_and_hyphenated_linebreaks(self):
        sample = 'bo`lgan ko`rinish g`ovak ta"sir ma"lum ya‟ni'
        norm = normalize_text(sample, block_type="paragraph")
        self.assertEqual(norm, "boʻlgan koʻrinish gʻovak taʼsir maʼlum yaʼni")

        repaired, cnt = repair_hyphenated_linebreaks("Timu-\nrid va environ-\nment")
        self.assertEqual(cnt, 2)
        self.assertEqual(repaired, "Timurid va environment")

    def test_quality_gate_routes_symbol_pua_math_to_vision(self):
        pg = {
            "page": 78,
            "blocks": [
                {"type": "formula", "text": r"2 \sin \left(45 \pm \frac \right)"},
                {"type": "formula", "text": "\uf0e6 \uf06a \uf0f6 \uf0e7 45 \uf0b1 \uf0f7 \uf0e8 2 \uf0f8"},
            ],
            "continues_from_previous": False,
            "continues_to_next": False,
        }
        ev = evaluate_page_quality(pg, [])
        self.assertEqual(ev["route"], "VISION_RECOVERY")
        self.assertTrue(ev["error_categories"]["formula_error"])

    def test_true_degeneration_loop_detector_no_false_positives(self):
        from uzbek_corpus.qwen_client import has_true_degeneration_loop

        # Valid indentation, Markdown tables, ToC dot leaders, fill-in blanks must NEVER trigger
        self.assertIsNone(has_true_degeneration_loop("          Ich möchte Probleme des politischen Lebens"))
        self.assertIsNone(has_true_degeneration_loop("|---|---|---|---|\n| 1 | Aloy |  |"))
        self.assertIsNone(has_true_degeneration_loop("1-bob. Kirish .............................. 14"))
        self.assertIsNone(has_true_degeneration_loop("Javob: ________________________"))
        # Real whitespace runaway loops & repeated word loops MUST trigger
        self.assertEqual(has_true_degeneration_loop("\\n\\n  " * 35), "WHITESPACE_RUNAWAY_LOOP")
        self.assertEqual(has_true_degeneration_loop("\\t\\t\\t\\t\\n\\n" * 25), "WHITESPACE_RUNAWAY_LOOP")
        self.assertEqual(has_true_degeneration_loop("salom" * 15 + " " * 80), "TOKEN_REPETITION_LOOP")

    def test_single_column_liteparse_padding_strip_preserves_poetry(self):
        from uzbek_corpus.pipeline.correction_worker import _strip_single_column_liteparse_padding

        prose = "          Birinchi qator matni bu yerda davom etadi.\n          Ikkinchi qator ham uzun matn."
        stripped = _strip_single_column_liteparse_padding(prose, "SINGLE_COLUMN")
        self.assertFalse(stripped.startswith("   "))
        self.assertIn("Birinchi qator", stripped)
        # Multi-column layout must remain untouched
        self.assertEqual(_strip_single_column_liteparse_padding(prose, "MULTI_COLUMN"), prose)

    def test_scientific_validator_catches_all_page56_thermodynamics_corruptions(self):
        from uzbek_corpus.validators.scientific_validator import evaluate_scientific_integrity

        corrupted_p56 = {
            "page": 56,
            "blocks": [
                {"type": "paragraph", "text": r"R = \frac{\mu}{\mu_{gaz}} \quad (2.13)"},
                {"type": "paragraph", "text": "Masalan: Kislorodning gaz doimiysi: Ro = \\frac{2}{32} = 8314 = 8314 = 260 J/kg\uf0d7K ."},
                {"type": "paragraph", "text": "Havoning gaz doimiysi: Rhavo = \\frac{8314}{29} = 8314 = 287 J/kg\uf0d7K ."},
                {"type": "list", "text": "7. Agar manometrning ko'rsatkichi r=0,245 mPa ... Javob: Pmut=0,33 MPa"},
                {"type": "list", "text": "9. SO gazi berilgan bo'lib, harorati 150 S ga teng. v= P = 1 10\uf0d7 5 = 0,85 m /kg rho = 1 = 1,17 kg/m3 0,85"},
                {"type": "list", "text": "11. O2 gazi berilgan bo'lib, harorati 280 0 S ga teng. Javob: v =0,062 m3 /kg"},
            ],
        }
        raw_ocr = (
            "(2.13)\n7. Agar...\nJavob: 1\n8. Simobli...\nJavob: 2\n9. SO gazi...\n"
            "10. 1 kg...\nJavob: 3\n11. O2 gazi...\nJavob: 4\n12. Bosimi...\nJavob: 5\n"
            "13. -20 0 S...\nJavob: 6\n3 - AMALIY MASHG'ULOT\nGAZLAR ARALASHMASI\n(3.1)\n(3.2)\n(3.3)\n(3.4)\n"
            + ("x" * 1200)
        )
        res = evaluate_scientific_integrity(corrupted_p56, raw_ocr_text=raw_ocr)
        reasons = {f["reason"] for f in res["flags"]}
        self.assertTrue(res["is_scientific_page"])
        self.assertTrue(res["has_critical_error"])
        self.assertIn("UNDELIMITED_LATEX_IN_PROSE", reasons)
        self.assertIn("BROKEN_EQUATION_CHAIN", reasons)
        self.assertIn("MEASUREMENT_UNIT_CORRUPTION", reasons)
        self.assertIn("TEMPERATURE_DEGREE_CORRUPTION", reasons)
        self.assertIn("SCIENTIFIC_NOTATION_CORRUPTION", reasons)
        self.assertIn("CHEMICAL_FORMULA_CORRUPTION", reasons)
        self.assertIn("UNIT_CASE_INCONSISTENCY_REVIEW", reasons)
        self.assertIn("EXERCISE_CONTENT_INCOMPLETE", reasons)
        self.assertIn("EQUATION_NUMBER_MISSING", reasons)
        self.assertIn("CONTENT_COMPLETENESS_LOSS", reasons)

        # Verify quality gate routes it to VISION_RECOVERY (never CLEAN_CANDIDATE!)
        ev = evaluate_page_quality(corrupted_p56, [], ocr_page={"page": 56, "text": raw_ocr, "text_items": []})
        self.assertEqual(ev["route"], "VISION_RECOVERY")
        self.assertTrue(ev["error_categories"]["unit_error"])
        self.assertTrue(ev["error_categories"]["scientific_notation_error"])
        self.assertTrue(ev["error_categories"]["exercise_completeness_error"])

    def test_milestone_exporter_blocks_corrupted_scientific_section(self):
        from uzbek_corpus.pipeline.milestone_exporter import assemble_milestone_document

        doc_meta = {"sha256": "abc123", "document_sha256": "abc123", "source": "ZiyoNET", "pdf_path": ""}
        bad_page = {
            "page": 56,
            "blocks": [
                {"type": "heading", "text": "Masalalar"},
                {"type": "paragraph", "text": "Ro = \\frac{2}{32} = 8314 = 8314 = 260 J/kg\uf0d7K"},
                {"type": "list", "text": "11. O2 gazi harorati 280 0 S, v = 0,062 m3/kg, 1 10 5"},
            ],
            "continues_from_previous": False,
            "continues_to_next": False,
            "source_tier": "test",
            "candidate_ref": "test",
            "source_verified": False,
            "inference_model": "zehnmind-26b-v41",
            "unresolved_issues": [],
        }
        accepted, deferred, quarantined, _ = assemble_milestone_document(
            doc_meta, [bad_page], doc_complete_in_snapshot=True,
            all_snapshot_page_nums={56}, skipped_page_reasons={}, use_pdf_outline=False,
        )
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(quarantined), 1)
        q_errs = quarantined[0]["hard_errors"]
        self.assertTrue(any(e.startswith("SCIENTIFIC:") for e in q_errs), q_errs)

    def test_chemical_validator_catches_izatin_fragmented_structures_and_blocks_export(self):
        from uzbek_corpus.pipeline.milestone_exporter import assemble_milestone_document
        from uzbek_corpus.validators.chemical_validator import (
            evaluate_chemical_integrity,
            validate_smiles_syntax,
        )

        corrupted_chem_p75 = {
            "page": 75,
            "blocks": [
                {"type": "formula", "text": "H"},
                {"type": "formula", "text": "HNO_3"},
                {"type": "paragraph", "text": "Izatin (II) to‗qizil rangli kristall modda. U o-aminofenilglioksil kislota (I) ning laktoni hisoblanadi. Ishqor qo‗shib qizdirilganda hosil qiladi."},
                {"type": "formula", "text": r"H_2O \quad 0"},
                {"type": "formula", "text": r"NH, \quad NOH"},
                {"type": "formula", "text": "I"},
                {"type": "formula", "text": "III"},
                {"type": "paragraph", "text": 'Izatin asosan imid (III) shaklida mavjud bo_ladi. Ko"p geteroatomli besh a"zoli geterotsiklik birikmalar: oksazol, imidazol, tiazol.'},
            ],
            "continues_from_previous": False,
            "continues_to_next": False,
        }
        chem = evaluate_chemical_integrity(corrupted_chem_p75, embedded_image_count=4)
        reasons = {f["reason"] for f in chem["flags"]}
        self.assertTrue(chem["is_chemical_page"])
        self.assertTrue(chem["has_critical_chemical_error"])
        self.assertIn("FRAGMENTED_MOLECULAR_STRUCTURE", reasons)
        self.assertIn("MISCLASSIFIED_CHEMICAL_LABEL", reasons)

        # SMILES validation
        ok_isatin, errs_isatin = validate_smiles_syntax("O=C1C(=O)Nc2ccccc12")
        self.assertTrue(ok_isatin, errs_isatin)
        bad_sm, bad_errs = validate_smiles_syntax("O=C1C(=O)Nc2ccccc2")  # unclosed ring 1
        self.assertFalse(bad_sm)
        self.assertTrue(any("UNCLOSED_SMILES_RINGS" in e for e in bad_errs))

        # Uzbek underscore / U+2017 / quote repair MUST fix prose while preserving LaTeX subscripts!
        uz_chem = 'bo_ladi qo_shib ko_p Ko"p a"zoli bo‗ladi qo‗shib $HNO_3$ $H_2O$ $R_{O_2}$'
        norm = normalize_text(uz_chem, block_type="paragraph")
        self.assertIn("boʻladi qoʻshib koʻp Koʻp aʼzoli boʻladi qoʻshib", norm)
        self.assertIn("$HNO_3$", norm)
        self.assertIn("$H_2O$", norm)
        self.assertIn("$R_{O_2}$", norm)

        # Milestone exporter MUST quarantine fragmented chemical sections
        doc_meta = {"sha256": "chem123", "source": "ZiyoNET", "pdf_path": ""}
        pg_rec = {
            **corrupted_chem_p75,
            "source_tier": "test",
            "candidate_ref": "test",
            "source_verified": False,
            "inference_model": "zehnmind-26b-v41",
            "unresolved_issues": [],
        }
        accepted, _deferred, quarantined, _ = assemble_milestone_document(
            doc_meta, [pg_rec], doc_complete_in_snapshot=True,
            all_snapshot_page_nums={75}, skipped_page_reasons={}, use_pdf_outline=False,
        )
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(quarantined), 1)
        self.assertTrue(any(e.startswith("CHEMICAL:") for e in quarantined[0]["hard_errors"]))

    def test_engineering_validator_catches_p61_p62_corruptions_and_blocks_export(self):
        from uzbek_corpus.validators.engineering_validator import (
            check_numerical_consistency,
            evaluate_engineering_integrity,
            repair_uzbek_technical_encoding_glitches,
        )
        from uzbek_corpus.pipeline.milestone_exporter import assemble_milestone_document

        # 1. Contextual Uzbek intra-word Cyrillic-in-Latin repair preserves TI-MЭM-400!
        repaired, fixes = repair_uzbek_technical_encoding_glitches(
            "TI-MЭM-400 tizimida maщsulot katta aщamiyatga ega va kыrsatishlardan iborat."
        )
        self.assertIn("TI-MЭM-400", repaired)
        self.assertIn("mahsulot", repaired)
        self.assertIn("ahamiyatga", repaired)
        self.assertIn("koʻrsatishlardan", repaired)
        self.assertEqual(len(fixes), 3)

        # 2. Corrupted p.61 + p.62 blocks trigger technical notation, table-prose contamination, title-block, & export block
        corrupted_p62 = {
            "page": 62,
            "blocks": [
                {
                    "type": "table",
                    "text": (
                        "№ Kursatkich Kattalik chegarasi Abs dA Dinamik kursatkichlar\n"
                        "200 220 180 1 1.11 1.11 1 1 45 55 30\n\n"
                        "Xisoblashni kompyuterda MATLAB dasturi asosida 3 sigimli ob'ekt modelini borligini inobatga olib, kabul kilamiz.\n"
                        "Bunga karaganda K= K1*K2*K3 bu erda xar bir sigimning kuchaytirish koeffitsienti.\n"
                        "TI-MЭM-400 tizimida ekstraksiya paxta moyi ishlab chiqarish. Varoq 64\n"
                        "O'zg Varoq Xujjat Imzo Sana"
                    ),
                },
                {
                    "type": "paragraph",
                    "text": "tmax =220o S ; tmin =180o S; turt=200o S; chegarasi = +- 1o S",
                },
            ],
            "continues_from_previous": False,
            "continues_to_next": False,
        }
        eng = evaluate_engineering_integrity(corrupted_p62)
        reasons = {f["reason"] for f in eng["flags"]}
        self.assertTrue(eng["has_critical_engineering_error"])
        self.assertIn("TABLE_PROSE_CONTAMINATION_UNPIPED", reasons)
        self.assertIn("TABLE_CONTAINS_TITLE_BLOCK_ARTIFACT", reasons)
        self.assertIn("TECHNICAL_TEMPERATURE_NOTATION_CORRUPTION", reasons)
        self.assertIn("TECHNICAL_PM_NOTATION_CORRUPTION", reasons)
        self.assertIn("TECHNICAL_INDEX_FLATTENED", reasons)

        # 3. Numerical consistency validator detects T1/T3 conflict and distinguishes source-confirmed vs OCR-introduced
        clean_p62 = {
            "page": 62,
            "blocks": [
                {
                    "type": "table",
                    "text": (
                        "| Dinamik kursatkichlar: $K_1$ | Dinamik kursatkichlar: $K_2$ | Dinamik kursatkichlar: $K_3$ | Dinamik kursatkichlar: $T_1$ | Dinamik kursatkichlar: $T_2$ | Dinamik kursatkichlar: $T_3$ |\n"
                        "| --- | --- | --- | --- | --- | --- |\n"
                        "| 1.11 | 1 | 1 | 45 | 55 | 30 |"
                    ),
                },
                {
                    "type": "paragraph",
                    "text": "Demak, $K = K_1 \\cdot K_2 \\cdot K_3 = 1.11$. $K_1 = 1.11$; $K_2 = 1$; $K_3 = 1$. $T_3 = 45$; $T_2 = 55$; $T_1 = 30$;",
                },
            ],
        }
        # Without native source confirmation -> flags unconfirmed conflict
        nc_unconf = check_numerical_consistency(clean_p62)
        self.assertTrue(nc_unconf["has_unconfirmed_conflict"])
        self.assertEqual({c["variable"] for c in nc_unconf["conflicts"]}, {"T1", "T3"})
        self.assertEqual({c["variable"] for c in nc_unconf["consistent"]}, {"K1", "K2", "K3", "T2"})

        # With native PDF confirmation -> preserves genuine source inconsistency without flagging OCR corruption!
        nc_conf = check_numerical_consistency(
            clean_p62,
            native_table_vals=nc_unconf["table_parameters"],
            native_text_vals=nc_unconf["text_parameters"],
        )
        self.assertFalse(nc_conf["has_unconfirmed_conflict"])
        self.assertTrue(nc_conf["has_source_confirmed_conflict"])

        # 4. Milestone exporter MUST block corrupted engineering table / prose-in-table sections
        doc_meta = {"sha256": "eng123", "source": "ZiyoNET", "pdf_path": ""}
        pg_rec = {
            **corrupted_p62,
            "source_tier": "test",
            "candidate_ref": "test",
            "source_verified": False,
            "inference_model": "zehnmind-26b-v41",
            "unresolved_issues": [],
        }
        accepted, _deferred, quarantined, _ = assemble_milestone_document(
            doc_meta, [pg_rec], doc_complete_in_snapshot=True,
            all_snapshot_page_nums={62}, skipped_page_reasons={}, use_pdf_outline=False,
        )
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(quarantined), 1)
        self.assertTrue(any(e.startswith("ENGINEERING:") for e in quarantined[0]["hard_errors"]))

    def test_mixed_layout_borderless_table_and_model_provenance(self):
        from uzbek_corpus.validators.layout_analyzer import (
            analyze_layout,
            detect_mixed_layout_and_borderless_regions,
        )

        # 1. Borderless parallel Q&A columns + full-width heading between regions (no gridlines!)
        synthetic_lines = [
            {"x0": 72.0, "y0": 50.0, "x1": 295.0, "y1": 65.0, "text": "Maʼruza yakunida talaba biladi (Bilim):", "is_bold": True},
            {"x0": 325.0, "y0": 50.0, "x1": 540.0, "y1": 65.0, "text": "Qaysi savollar beriladi:", "is_bold": True},
            {"x0": 72.0, "y0": 70.0, "x1": 295.0, "y1": 85.0, "text": "Mavzuning ilmiy-nazariy mazmunini biladi.", "is_bold": False},
            {"x0": 325.0, "y0": 70.0, "x1": 540.0, "y1": 85.0, "text": "Ilmiy-nazariy mazmuni nimadan iborat?", "is_bold": False},
            {"x0": 72.0, "y0": 100.0, "x1": 295.0, "y1": 115.0, "text": "Amaliyot yakunida talaba tushunadi (Koʻnikma):", "is_bold": True},
            {"x0": 325.0, "y0": 100.0, "x1": 540.0, "y1": 115.0, "text": "Qanday topshiriqlar beriladi:", "is_bold": True},
            {"x0": 200.0, "y0": 150.0, "x1": 420.0, "y1": 168.0, "text": "Dars jarayoni va uning bosqichlari:", "is_bold": True},
        ]
        res = detect_mixed_layout_and_borderless_regions(
            synthetic_lines, page_width=595.3, page_height=841.9, bordered_table_bboxes=[]
        )
        self.assertTrue(res["is_mixed_layout"])
        self.assertEqual(res["borderless_table_count"], 1)
        self.assertEqual(res["full_width_heading_count"], 1)
        self.assertIn("PARALLEL_QA_COLUMNS", res["region_types"])
        self.assertIn("FULL_WIDTH_HEADING", res["region_types"])

        # 2. Pure borderless 2-column table (short aligned cells, 0 gridlines) vs multi-column prose
        borderless_tbl_lines = [
            {"x0": 70.0, "y0": 60.0, "x1": 180.0, "y1": 74.0, "text": "Parametr", "is_bold": True},
            {"x0": 300.0, "y0": 60.0, "x1": 400.0, "y1": 74.0, "text": "Qiymati", "is_bold": True},
            {"x0": 70.0, "y0": 82.0, "x1": 180.0, "y1": 96.0, "text": "Harorat", "is_bold": False},
            {"x0": 300.0, "y0": 82.0, "x1": 400.0, "y1": 96.0, "text": "200 °C", "is_bold": False},
            {"x0": 70.0, "y0": 104.0, "x1": 180.0, "y1": 118.0, "text": "Bosim", "is_bold": False},
            {"x0": 300.0, "y0": 104.0, "x1": 400.0, "y1": 118.0, "text": "0.5 MPa", "is_bold": False},
        ]
        bdl = detect_mixed_layout_and_borderless_regions(
            borderless_tbl_lines, page_width=595.3, page_height=841.9
        )
        self.assertEqual(bdl["borderless_table_count"], 1)
        self.assertIn("BORDERLESS_TABLE", bdl["region_types"])

    def test_adaptive_thinking_3_levels_independent_verification_and_guard(self):
        from unittest.mock import patch
        from uzbek_corpus.pipeline.adaptive_thinking import (
            adjudicate_complex_page,
            classify_processing_level,
            is_section_boundary_ambiguous,
            verify_adjudicated_decision,
        )

        # 1. Three-level routing policy
        l1 = classify_processing_level([])
        self.assertEqual(l1["level"], "LEVEL_1")
        self.assertFalse(l1["thinking_enabled"])
        self.assertEqual(l1["budget"]["max_tokens"], 0)

        l2 = classify_processing_level(["UZBEK_CYRILLIC_CORRUPTION", "NEEDS_CONTEXT"])
        self.assertEqual(l2["level"], "LEVEL_2")
        self.assertFalse(l2["thinking_enabled"])

        l3_math = classify_processing_level(["INCOMPLETE_LATEX_FRAC", "BROKEN_EQUATION_CHAIN"])
        self.assertEqual(l3_math["level"], "LEVEL_3")
        self.assertTrue(l3_math["thinking_enabled"])
        self.assertEqual(l3_math["task_type"], "formula_recovery")

        l3_chem = classify_processing_level(["FRAGMENTED_MOLECULAR_STRUCTURE"])
        self.assertEqual(l3_chem["level"], "LEVEL_3")
        self.assertEqual(l3_chem["task_type"], "chemical_structure")

        l3_unknown = classify_processing_level(["UNSEEN_SCAN_FOLD_SHADOW"])
        self.assertEqual(l3_unknown["level"], "LEVEL_3")
        self.assertEqual(l3_unknown["task_type"], "unknown_corruption")

        # 2. Selective ambiguous section boundary heuristic (never sends clear headings or captions)
        self.assertFalse(is_section_boundary_ambiguous({"type": "heading", "text": "4.1. Erkin yoki gravitatsion suv"}))
        self.assertFalse(is_section_boundary_ambiguous({"type": "heading", "text": "11.8-rasm. Buzilishlar shakllari"}))
        self.assertTrue(is_section_boundary_ambiguous({"type": "heading", "text": "Dars jarayoni va uning bosqichlari:"}))

        # 3. Independent verification MUST override model ACCEPT_CANDIDATE when candidate still has broken math!
        broken_page = {
            "page": 56,
            "blocks": [{"type": "formula", "text": r"$$R_o = \frac{2}{32} = 8314 = 8314 = 260$$"}],
        }
        model_accept = {
            "decision": "ACCEPT_CANDIDATE",
            "error_types": [],
            "selected_candidate": "primary",
            "required_evidence": "NONE",
            "source_evidence_sufficient": True,
            "reason_summary": "Looks plausible.",
            "remaining_uncertainty": False,
        }
        iv = verify_adjudicated_decision(model_accept, selected_page_obj=broken_page)
        self.assertFalse(iv["approved"])
        self.assertEqual(iv["final_decision"], "VISION_RECOVERY")
        self.assertTrue(any("BROKEN_EQUATION_CHAIN" in e for e in iv["blocking_errors"]))

        # 4. End-to-end mocked Level-3 adjudication verifies structured decision + independent gate
        mock_call = {
            "ok": True,
            "result": {
                "decision": "VISION_RECOVERY",
                "error_types": ["FORMULA_CORRUPTION", "MISSING_SYMBOL"],
                "selected_candidate": None,
                "required_evidence": "ORIGINAL_PDF_REGION",
                "source_evidence_sufficient": False,
                "reason_summary": "Equation chain has duplicated 8314 and missing numerator/units.",
                "remaining_uncertainty": True,
            },
            "model_id": "zehnmind-26b-v41",
            "thinking_mode_used": "explicit_enable_thinking",
            "reasoning_chars": 140,
            "usage": {"input_tokens": 420, "output_tokens": 95, "reasoning_tokens": 48},
            "latency_sec": 1.25,
            "finish_reason": "stop",
        }
        with patch("uzbek_corpus.pipeline.adaptive_thinking._call_zehnmind_adjudication", return_value=mock_call):
            adj = adjudicate_complex_page(
                job_id="test_job_p56",
                document_sha256="sha56",
                page_id=56,
                raw_ocr_text="Ro = 8314 / 32 = 260 J/(kg*K)",
                primary_candidate=broken_page,
                deterministic_candidate=broken_page,
                detected_flags=[{"page": 56, "reason": "BROKEN_EQUATION_CHAIN"}],
                log_telemetry=False,
            )
            self.assertTrue(adj["ok"])
            self.assertEqual(adj["model_id"], "zehnmind-26b-v41")
            self.assertEqual(adj["decision"]["decision"], "VISION_RECOVERY")
            self.assertEqual(adj["usage"]["reasoning_tokens"], 48)


if __name__ == "__main__":
    unittest.main()
