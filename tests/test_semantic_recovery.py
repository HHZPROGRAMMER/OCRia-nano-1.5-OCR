import unittest
from unittest.mock import patch

from uzbek_corpus.pipeline.semantic_recovery import (
    adjudicate_grounded_heading, native_page_matches, recover_semantic_block,
)


class SemanticRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.draft = "Oʻqituvchi matnni yoki yozdi va roʻyxatga 12 ta kitobni kiritdi."
        self.source = "Oʻqituvchi matnni qayta yozdi va roʻyxatga 12 ta kitobni kiritdi."
        self.page = {"page": 3, "blocks": [{"type": "paragraph", "text": self.draft}]}
        self.evidence = {"regions": [{"text": self.source, "bbox": [12, 25, 300, 45], "bold": False}],
                         "previous_page_native": "Korpus haqida", "next_page_native": "Roʻyxat davom etadi",
                         "outline": [(2, "Inventar", 2)], "page_width": 600}

    def recover(self, response):
        with patch("uzbek_corpus.pipeline.semantic_recovery._call_zehnmind_adjudication", return_value={
            "ok": True, "result": {"decision": "REPAIR", "source_region": 0, "text": response}, "error": None,
            "usage": {"input_tokens": 40, "output_tokens": 30}, "thinking_mode_used": "explicit",
            "model_id": "zehnmind-26b-v41", "latency_sec": 1,
        }) as transport, patch("uzbek_corpus.pipeline.semantic_recovery.record_thinking_event"):
            result = recover_semantic_block(
                job_id="test", doc_sha="doc", page=self.page, original=self.page, raw_ocr=self.draft,
                flags={"SEMANTIC_CORRUPTION"}, evidence=self.evidence, crop=lambda _: "TEST_CROP",
            )
            request = transport.call_args.kwargs
            self.assertTrue(request["enable_thinking"])
            self.assertEqual(request["image_b64"], "TEST_CROP")
            self.assertIn("previous_page_native", request["user_payload"]["context"])
            return result

    def test_contextual_word_is_repaired_from_exact_source(self):
        result = self.recover(self.source)
        self.assertEqual(result["page_obj"]["blocks"][0]["text"], self.source)
        self.assertTrue(native_page_matches(result["page_obj"], self.evidence))
        self.assertEqual(self.page["blocks"][0]["text"], self.draft)

    def test_invented_number_and_reordered_text_are_rejected(self):
        self.assertIsNone(self.recover(self.source.replace("12", "13"))["page_obj"])
        reordered = {"blocks": [{"type": "paragraph", "text": " ".join(reversed(self.source.split()))}]}
        self.assertFalse(native_page_matches(reordered, self.evidence))

    def test_exact_native_text_uses_no_model(self):
        self.page["blocks"][0]["text"] = self.source
        with patch("uzbek_corpus.pipeline.semantic_recovery._call_zehnmind_adjudication") as model:
            self.assertIsNone(recover_semantic_block(job_id="test", doc_sha="doc", page=self.page,
                                                    original=self.page, raw_ocr=self.source,
                                                    flags={"SEMANTIC_CORRUPTION"}, evidence=self.evidence))
            model.assert_not_called()

    def test_crop_verified_repair_when_native_has_scan_ocr_typo(self):
        self.page["blocks"][0]["text"] = "Bu asar moddiy bo'lmagan mohiyatdir va roʻyxatga 12 ta kitob kiritildi."
        self.evidence["regions"][0]["text"] = "Bu asar moddiy boMmagan mohiyatdir va roʻyxatga 12 ta kitob kiritildi."
        clean = "Bu asar moddiy boʻlmagan mohiyatdir va roʻyxatga 12 ta kitob kiritildi."
        result = self.recover(clean)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["page_obj"]["blocks"][0]["text"], clean)

    def test_boundary_requires_matching_standalone_native_region(self):
        heading = "Maʼlumotlarni tekshirish va natijani baholash:"
        page = {"page": 3, "blocks": [{"type": "heading", "text": heading}, self.page["blocks"][0]]}
        verdict = {(3, "malumotlarni tekshirish va natijani baholash"): "uncertain"}
        self.evidence["regions"].insert(0, {"text": heading, "bbox": [12, 0, 300, 12], "bold": False})
        with patch("uzbek_corpus.pipeline.semantic_recovery.adjudicate_ambiguous_section_boundary", return_value={
            "ok": True, "model_id": "zehnmind-26b-v41", "latency_sec": 1, "usage": {},
            "decision": {"source_evidence_sufficient": True, "remaining_uncertainty": False,
                         "is_genuine_section_boundary": True, "classified_role": "SECTION_HEADING"},
        }) as model, patch("uzbek_corpus.pipeline.semantic_recovery.record_thinking_event"):
            self.assertTrue(adjudicate_grounded_heading(job_id="test", doc_sha="doc", page=page,
                                                       evidence=self.evidence, source_verdicts=verdict)["accepted"])
            self.evidence["regions"][0]["bbox"] = [12, 0, 300, 20]
            self.assertIsNone(adjudicate_grounded_heading(job_id="test", doc_sha="doc", page=page,
                                                         evidence=self.evidence, source_verdicts=verdict))
            self.assertEqual(model.call_count, 1)
