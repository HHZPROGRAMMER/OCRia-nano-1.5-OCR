import unittest

from uzbek_corpus.pipeline.column_recovery import (
    detect_block_repetition,
    detect_repetitive_generation,
    reconstruct_page_from_segments,
)
from uzbek_corpus.validators.content_classifier import (
    classify_page_content,
    detect_scripts_and_rtl,
    detect_two_up_page_numbers,
    detect_uzbek_cyrillic_corruption,
    validate_numerical_references,
)
from uzbek_corpus.validators.layout_analyzer import (
    analyze_layout,
    detect_column_layout,
    detect_probable_ocr_table,
    locate_region_bbox,
    reconstruct_column_reading_order,
    segment_dense_page,
)
from uzbek_corpus.validators.layout_preprocessor import preprocess_page
from uzbek_corpus.validators.quality_gate import (
    evaluate_page_quality,
    validate_continuity,
    validate_output,
)
from uzbek_corpus.validators.recovery_router import (
    aggregate_page_flags,
    canonical_status_for_route,
    route_page_category,
    route_recovery,
)
from uzbek_corpus.validators.table_validator import (
    extract_table_structure,
    render_structured_table_markdown,
    validate_table,
    validate_table_against_source,
)
from uzbek_corpus.validators.text_normalizer import (
    compare_numbers,
    compute_length_ratio,
    detect_corruption,
    detect_repeated_running_headers,
    normalize_text,
    numbers_equivalent,
    postprocess_page_blocks,
    repair_literal_newlines,
    validate_latex_formulas,
)


class TestValidators(unittest.TestCase):
    def test_uzbek_normalization_and_literal_newlines(self):
        self.assertEqual(
            normalize_text("Узбекистонда илмий тадқиқотлар."),
            "Ўзбекистонда илмий тадқиқотлар.",
        )
        self.assertEqual(
            normalize_text("O'zbekiston Respublikasining ta'lim tizimi."),
            "O\u02bbzbekiston Respublikasining ta\u02bclim tizimi.",
        )
        repaired, count = repair_literal_newlines(
            r"босди,\nБир кун $\neq 0$ ва $\nabla f + \nu = 1$."
        )
        self.assertEqual(count, 1)
        self.assertIn("босди,\nБир", repaired)
        self.assertIn(r"\neq", repaired)
        self.assertIn(r"\nabla", repaired)
        self.assertIn(r"\nu", repaired)

    def test_precision_numerical_validation(self):
        self.assertTrue(numbers_equivalent("D=b²-4ac", "$D=b^{2}-4ac$"))
        # Thousands separator equivalence
        self.assertTrue(compare_numbers("Narxi 1 000 so'm", "Narxi 1000 soʻm")["equivalent"])
        # Leading zero technical codes must NOT be equated
        res_lz = compare_numbers("Operatsiya 005 va 010", "Operatsiya 5 va 10")
        self.assertFalse(res_lz["equivalent"])
        self.assertTrue(res_lz["leading_zero_mismatch"])
        # Exponents x^2 vs x^3 must NOT be equated
        self.assertFalse(compare_numbers("x^2 + 1", "x^3 + 1", has_formulas=True)["equivalent"])
        # Edge page number removed by Qwen is safely recognized
        res_pg = compare_numbers("Matn 2024 yil.\n\n13\n", "Matn 2024 yil.", page_id=13)
        self.assertTrue(res_pg["equivalent"])
        self.assertEqual(res_pg["reason"], "EDGE_PAGE_NUMBER_REMOVED")

    def test_whitespace_aware_length_ratio(self):
        # LiteParse ASCII horizontal padding false positive
        raw_padded = ("   Matn    so'zlar    " + " " * 60 + "davomi.\n") * 5
        restored = "Matn soʻzlar davomi.\n" * 5
        info = compute_length_ratio(raw_padded, restored)
        self.assertLess(info["raw_ratio"], 0.70)
        self.assertTrue(info["within_bounds"])
        # Genuine omission is still caught
        short = compute_length_ratio("Uzun matn " * 40, "Qisqa.")
        self.assertFalse(short["within_bounds"])

    def test_math_and_corruption_detection(self):
        self.assertEqual(validate_latex_formulas(r"$$\Delta G(y,x)=0$$", "formula"), [])
        self.assertIn("UNBALANCED_MATH_BRACES", validate_latex_formulas(r"$\frac{a}{b$", "formula"))
        self.assertIn("UNBALANCED_LEFT_RIGHT", validate_latex_formulas(r"$\left(x+1)$", "formula"))
        self.assertIn("INCOMPLETE_LATEX_FRAC", validate_latex_formulas(r"$\frac{a}$", "formula"))
        self.assertIn(
            "CONTEXTUAL_MIXED_SCRIPT_REVIEW",
            detect_corruption("Тўкин Quyosh нурида баҳор келди ва дарахтлар гуллади."),
        )
        self.assertIn(
            "INTRA_WORD_MIXED_SCRIPT",
            detect_corruption("халқning тарихи"),
        )
        self.assertIn(
            "CYRILLIC_CASE_CORRUPTION_REVIEW",
            detect_corruption("ПаЕ Платон асарлари ҳақида."),
        )

    def test_table_structure_merged_cells_and_source_validation(self):
        good = "| A | B |\n|---|---|\n| 1 | 2 |"
        bad = "| A | B |\n|---|---|\n| 1 |"
        self.assertEqual(validate_table(good), [])
        self.assertTrue(validate_table(bad))

        # Sparse merged-cell operation table (like ziyonet_107812 p.13)
        merged_md = "\n".join([
            "| Op | Step | Desc | Base | Clamp | Machine |",
            "|---|---|---|---|---|---|",
            "| 005 | | Turn | | B | Lathe |",
            "| | 1 | Face A | | | |",
            "| | 2 | Turn Ø71 mm | | | 1P365 |",
            "| | 3 | Turn Ø70 mm | | | |",
            "| | 4 | Chamfer 45° | | | |",
        ])
        struct = extract_table_structure(merged_md, caption="3-jadval")
        self.assertEqual(struct["numbering"], "3-jadval")
        self.assertTrue(struct["merged_cells"])
        rendered = render_structured_table_markdown(struct)
        self.assertEqual(validate_table(rendered), [])
        issues = validate_table_against_source(merged_md, ocr_text="005 010 Ø71 mm 45°")
        codes = {i["code"] for i in issues}
        self.assertIn("TABLE_MERGED_CELL_REVIEW", codes)
        self.assertIn("TABLE_LEADING_ZERO_LOST", codes)

    def test_v2_layout_column_reconstruction_and_crop_locator(self):
        # Single-column page with word-level text_items on same y-lines must NOT be MIXED_LAYOUT
        sc_items = []
        for row in range(10):
            y = 100 + row * 30
            sc_items.append({"text": "LeftWord", "x": 80, "y": y, "width": 180, "height": 15})
            sc_items.append({"text": "MiddleWord", "x": 270, "y": y, "width": 160, "height": 15})
            sc_items.append({"text": "RightWord", "x": 440, "y": y, "width": 160, "height": 15})
        sc_page = {"page": 1, "width": 700, "height": 1000, "text": "x", "text_items": sc_items}
        self.assertEqual(analyze_layout(sc_page)["layout"], "SINGLE_COLUMN")

        # True two-column poetry page with clear vertical gutter
        col_items = []
        for row in range(8):
            y = 120 + row * 40
            col_items.append({"text": f"Left line {row}", "x": 60, "y": y, "width": 200, "height": 16})
            col_items.append({"text": f"Right line {row}", "x": 420, "y": y, "width": 200, "height": 16})
        col_page = {"page": 2, "width": 700, "height": 1000, "text": "x", "text_items": col_items}
        analysis = analyze_layout(col_page)
        self.assertIn(analysis["layout"], {"MULTI_COLUMN", "POETRY_MULTI_COLUMN"})
        rebuilt = reconstruct_column_reading_order(col_page)
        self.assertIsNotNone(rebuilt)
        self.assertLess(
            rebuilt["reconstructed_text"].index("Left line 7"),
            rebuilt["reconstructed_text"].index("Right line 0"),
        )

        # Targeted formula region bbox locator
        crop = locate_region_bbox(col_page, "Left line 2 Left line 3")
        self.assertIsNotNone(crop)
        self.assertLess(crop["y1"] - crop["y0"], 0.40)

        # Probable missed table detection
        tbl_items = []
        for row in range(5):
            y = 150 + row * 35
            tbl_items.append({"text": f"00{row}", "x": 60, "y": y, "width": 50, "height": 15})
            tbl_items.append({"text": f"Item{row}", "x": 200, "y": y, "width": 90, "height": 15})
            tbl_items.append({"text": f"{row * 10}%", "x": 450, "y": y, "width": 60, "height": 15})
        tbl_page = {"page": 3, "width": 700, "height": 1000, "text": "x", "text_items": tbl_items}
        self.assertTrue(detect_probable_ocr_table(tbl_page)["probable_table"])

    def test_continuity_router_and_page_quality_gate(self):
        errs = validate_continuity([
            {"page": 1, "continues_to_next": False, "continues_from_previous": False},
            {"page": 2, "continues_to_next": False, "continues_from_previous": True},
        ])
        self.assertEqual(len(errs), 1)
        self.assertEqual(errs[0]["reason"], "CONTINUITY_MISMATCH")

        self.assertEqual(route_recovery([{"reason": "NEEDS_IMAGE_REVIEW"}]), "VISION_RECOVERY")
        self.assertEqual(route_recovery([{"reason": "NEEDS_CONTEXT"}]), "TEXT_RECOVERY")
        self.assertEqual(route_recovery([{"reason": "NUMBER_REVIEW"}]), "SOURCE_AWARE_RECOVERY")
        self.assertEqual(route_recovery([]), "UNFLAGGED_CANDIDATE")

        self.assertEqual(route_page_category([]), "CLEAN_CANDIDATE")
        self.assertEqual(route_page_category([], transformations=[{"action": "nfc"}]), "DETERMINISTIC_FIX")
        self.assertEqual(route_page_category([{"reason": "CONTINUITY_MISMATCH"}]), "CROSS_PAGE_RECONCILIATION")

        pages = [[{"text": "RUNNING HEADER"}, {"text": f"Body {i}"}] for i in range(6)]
        self.assertIn("RUNNING HEADER", detect_repeated_running_headers(pages))

        # Page with only metadata flag + literal newline resolves cleanly to DETERMINISTIC_FIX
        pg_obj = {
            "page": 5,
            "blocks": [
                {"type": "paragraph", "text": r"O'zbekiston\nRespublikasi."},
                {"type": "paragraph", "text": "www.ziyouz.com kutubxonasi"},
            ],
            "continues_from_previous": False,
            "continues_to_next": False,
        }
        ocr_pg = {
            "page": 5,
            "width": 700,
            "height": 1000,
            "text": "O'zbekiston Respublikasi.\nwww.ziyouz.com kutubxonasi\n5",
            "text_items": [
                {"text": "O'zbekiston Respublikasi.", "x": 80, "y": 150, "width": 500, "height": 16}
            ],
        }
        orig_flags = [
            {"page": 5, "reason": "LAYOUT_ARTIFACT_VERIFICATION"},
            {"page": 5, "reason": "NUMBER_REVIEW"},
            {"page": 5, "reason": "READING_ORDER_REVIEW", "layout": "UNKNOWN"},
        ]
        ev = evaluate_page_quality(
            pg_obj,
            orig_flags,
            ocr_page=ocr_pg,
            removed_artifacts=[{"type": "KNOWN_WATERMARK", "original": "www.ziyouz.com kutubxonasi"}],
        )
        self.assertEqual(ev["route"], "DETERMINISTIC_FIX")
        self.assertEqual(ev["remaining_flags"], [])
        self.assertEqual(len(ev["postprocessed_page"]["blocks"]), 1)
        self.assertIn("O\u02bbzbekiston\nRespublikasi.", ev["postprocessed_page"]["blocks"][0]["text"])

    def test_legacy_validate_output_compatibility(self):
        page = {
            "page": 1,
            "width": 100.0,
            "height": 100.0,
            "text": "Sample text line.",
            "text_items": [],
        }
        self.assertEqual(analyze_layout(page)["layout"], "UNKNOWN")
        self.assertEqual(preprocess_page(page, [])["text"], "Sample text line.")
        corrected = {
            "pages": [{
                "page": 1,
                "blocks": [{"type": "paragraph", "text": "Sample text line."}],
                "continues_from_previous": False,
                "continues_to_next": False,
            }],
            "issues": [],
        }
        self.assertEqual(validate_output([{"page": 1, "text": "Sample text line."}], corrected), [])

    def test_n_column_detection_repetition_and_reconstruction(self):
        # 1. Clean 3-column page
        items_3 = []
        for row in range(12):
            y = 80 + row * 60
            items_3.append({"text": f"ColA line {row}", "x": 50, "y": y, "width": 170, "height": 14})
            items_3.append({"text": f"ColB line {row}", "x": 265, "y": y, "width": 170, "height": 14})
            items_3.append({"text": f"ColC line {row}", "x": 480, "y": y, "width": 170, "height": 14})
        pg3 = {"page": 64, "width": 700, "height": 1000, "text": "x" * 6000, "text_items": items_3}
        lay3 = detect_column_layout(pg3)
        self.assertEqual(lay3["column_count"], 3)
        self.assertEqual(lay3["layout"], "THREE_COLUMN")
        self.assertFalse(lay3["ocr_columns_fused"])
        plan3 = segment_dense_page(pg3)
        self.assertEqual(len(plan3["segments"]), 3)
        self.assertFalse(any(s["requires_vision_crop"] for s in plan3["segments"]))

        # 2. Clean 4-column page
        items_4 = []
        for row in range(10):
            y = 100 + row * 65
            for ci, x0 in enumerate((40, 210, 380, 550)):
                items_4.append({"text": f"C{ci} line {row}", "x": x0, "y": y, "width": 130, "height": 14})
        pg4 = {"page": 2, "width": 720, "height": 1000, "text": "x" * 5000, "text_items": items_4}
        self.assertEqual(detect_column_layout(pg4)["column_count"], 4)

        # 3. Fused 3-column page (like ziyouz_2554.pdf p.64) -> requires targeted vision crop
        fused_items = []
        for row in range(25):
            y = 80 + row * 32
            if row % 3 == 0:
                fused_items.append({"text": "Fused col1 col2 col3 line", "x": 40, "y": y, "width": 620, "height": 12})
            elif row % 3 == 1:
                fused_items.append({"text": "Col1 only", "x": 40, "y": y, "width": 200, "height": 12})
                fused_items.append({"text": "Col2+Col3 fused", "x": 250, "y": y, "width": 410, "height": 12})
            else:
                fused_items.append({"text": "Col1+Col2 fused", "x": 40, "y": y, "width": 410, "height": 12})
                fused_items.append({"text": "Col3 only", "x": 460, "y": y, "width": 200, "height": 12})
        pg_fused = {"page": 64, "width": 700, "height": 1000, "text": "x" * 8400, "text_items": fused_items}
        lay_f = detect_column_layout(pg_fused)
        self.assertEqual(lay_f["column_count"], 3)
        self.assertTrue(lay_f["ocr_columns_fused"])
        plan_f = segment_dense_page(pg_fused)
        self.assertTrue(all(s["requires_vision_crop"] for s in plan_f["segments"]))

        # 4. Repetition detectors
        loop_txt = '{"type":"paragraph","text":"АСФАНДИЁРХОН, Хива хони (1910—18). У қатл этилган."}' * 5
        self.assertTrue(detect_repetitive_generation(loop_txt)[0])
        self.assertFalse(detect_repetitive_generation('{"pages":[{"page":1,"blocks":[{"type":"paragraph","text":"Нормал матн."}]}]}')[0])
        self.assertTrue(detect_block_repetition({
            "pages": [{"page": 1, "blocks": [
                {"type": "paragraph", "text": "А" * 60},
                {"type": "paragraph", "text": "А" * 60},
            ]}],
            "issues": [],
        })[0])

        # 5. Cross-column continuity reconstruction (hyphen merge + ALL-CAPS headword separation)
        seg_res = [
            {
                "segment_index": 0,
                "corrected": {
                    "pages": [{
                        "page": 64,
                        "blocks": [{"type": "paragraph", "text": "АСТРОНОМИЯ, космик жисмлар-"}],
                        "continues_from_previous": True,
                        "continues_to_next": True,
                    }],
                    "issues": [],
                },
            },
            {
                "segment_index": 1,
                "corrected": {
                    "pages": [{
                        "page": 64,
                        "blocks": [
                            {"type": "paragraph", "text": "нинг ҳаракатини ўрганади."},
                            {"type": "paragraph", "text": "АСТРОФИЗИКА, астрономия бўлими."},
                        ],
                        "continues_from_previous": True,
                        "continues_to_next": False,
                    }],
                    "issues": [],
                },
            },
        ]
        reconstructed, merges = reconstruct_page_from_segments(64, seg_res)
        self.assertEqual(merges, 1)
        blocks = reconstructed["pages"][0]["blocks"]
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0]["text"], "АСТРОНОМИЯ, космик жисмларнинг ҳаракатини ўрганади.")
        self.assertEqual(blocks[1]["text"], "АСТРОФИЗИКА, астрономия бўлими.")

    def test_arabic_multilingual_cyrillic_references_and_2up_pages(self):
        # 1. Arabic-Indic digit equivalence (۸۲۸ <-> 828)
        self.assertTrue(compare_numbers("ضرب تبريز سنة ۸۲۸", "ضرب تبريز سنة 828")["equivalent"])

        # 2. Arabic script & RTL/LTR collision detection without altering logical order
        ar_clean = "السلطان الاعظم شاهرخ بهادر — ас-Султон ал-аъзам"
        sc_clean = detect_scripts_and_rtl(ar_clean)
        self.assertTrue(sc_clean["has_arabic"])
        self.assertEqual(sc_clean["arabic_errors"], [])
        self.assertEqual(sc_clean["rtl_ltr_issues"], [])

        ar_corrupt = "اقواههمафва:иим \ufb50 UL3 قوه"
        sc_bad = detect_scripts_and_rtl(ar_corrupt)
        self.assertIn("ARABIC_PRESENTATION_FORM_CORRUPTION", sc_bad["arabic_errors"])
        self.assertIn("RTL_LTR_SCRIPT_COLLISION", sc_bad["rtl_ltr_issues"])

        # 3. Uzbek Cyrillic contextual corruption vs legitimate Russian
        uz_bad = "Бу китоб хакида маълумот килди ва укувчи учун факат огиз ва ёгоч тугри буйича."
        self.assertTrue(detect_uzbek_cyrillic_corruption(uz_bad)["flagged"])
        ru_clean = "В 1938 году в Ташкенте было проведено заседание для изучения истории страны и культуры."
        ru_res = detect_uzbek_cyrillic_corruption(ru_clean)
        self.assertTrue(ru_res["is_russian"])
        self.assertFalse(ru_res["flagged"])

        # 4. Dictionary numerical references (40:27, 113:1, 114:1)
        ref_ok = validate_numerical_references("40:27; 44:20; 113:1; 114:1.", "40:27; 44:20; 113:1; 114:1.")
        self.assertEqual(ref_ok["issues"], [])
        ref_bad = validate_numerical_references("40:27; 44:20; 113:1; 114:1.", "40:27; а44:20; 114:1.")
        reasons = {i["reason"] for i in ref_bad["issues"]}
        self.assertIn("NUMERICAL_REFERENCE_MISSING", reasons)
        self.assertIn("NUMERICAL_REFERENCE_GLUED", reasons)

        # 5. 2-up scanned book page numbers (468/469 on physical page 235)
        raw_2up = "468\n469\nНА:ДИМУН афсусланувчи: 40:27; 113:1.\nМатн давоми."
        nums_2up = detect_two_up_page_numbers(raw_2up, page_id=235)
        self.assertEqual(nums_2up, {"468", "469"})
        # Must NOT match 40 or 27 as page numbers
        self.assertNotIn("40", nums_2up)

        # 6. Grouped page flag aggregation (50 raw flags -> 1 grouped payload)
        many = [{"reason": "NEEDS_IMAGE_REVIEW", "original": f"seg_{i}"} for i in range(50)]
        agg = aggregate_page_flags(many, max_examples_per_reason=6)
        self.assertEqual(agg["total_raw_flags"], 50)
        self.assertEqual(agg["reason_count"], 1)
        self.assertEqual(len(agg["grouped_reasons"][0]["samples"]), 6)

        # 7. Section 10 canonical statuses
        self.assertEqual(canonical_status_for_route("DETERMINISTIC_FIX"), "DETERMINISTICALLY_RESOLVED")
        self.assertEqual(canonical_status_for_route("VISION_RECOVERY"), "VISION_RECOVERY_REQUIRED")
        self.assertEqual(canonical_status_for_route("CLEAN_CANDIDATE", source_verified=True), "SOURCE_VERIFIED")
        self.assertEqual(canonical_status_for_route("QUARANTINE"), "QUARANTINED")


if __name__ == "__main__":
    unittest.main()
