import unittest

from uzbek_corpus.validators.layout_analyzer import analyze_layout
from uzbek_corpus.validators.layout_preprocessor import preprocess_page
from uzbek_corpus.validators.quality_gate import validate_continuity, validate_output
from uzbek_corpus.validators.recovery_router import route_recovery
from uzbek_corpus.validators.table_validator import validate_table
from uzbek_corpus.validators.text_normalizer import (
    detect_corruption,
    detect_repeated_running_headers,
    normalize_text,
    numbers_equivalent,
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

    def test_math_and_corruption_detection(self):
        self.assertTrue(numbers_equivalent("D=b²-4ac", "$D=b^{2}-4ac$"))
        self.assertEqual(validate_latex_formulas(r"$$\Delta G(y,x)=0$$", "formula"), [])
        self.assertIn("UNBALANCED_MATH_BRACES", validate_latex_formulas(r"$\frac{a}{b$", "formula"))
        self.assertIn(
            "CONTEXTUAL_MIXED_SCRIPT_REVIEW",
            detect_corruption("Тўкин Quyosh нурида баҳор келди ва дарахтлар гуллади."),
        )
        self.assertIn(
            "CYRILLIC_CASE_CORRUPTION_REVIEW",
            detect_corruption("ПаЕ Платон асарлари ҳақида."),
        )

    def test_table_and_continuity_validators(self):
        good = "| A | B |\n|---|---|\n| 1 | 2 |"
        bad = "| A | B |\n|---|---|\n| 1 |"
        self.assertEqual(validate_table(good), [])
        self.assertTrue(validate_table(bad))

        errs = validate_continuity([
            {"page": 1, "continues_to_next": False, "continues_from_previous": False},
            {"page": 2, "continues_to_next": False, "continues_from_previous": True},
        ])
        self.assertEqual(len(errs), 1)
        self.assertEqual(errs[0]["reason"], "CONTINUITY_MISMATCH")

    def test_recovery_router_and_headers(self):
        self.assertEqual(route_recovery([{"reason": "NEEDS_IMAGE_REVIEW"}]), "VISION_RECOVERY")
        self.assertEqual(route_recovery([{"reason": "NEEDS_CONTEXT"}]), "TEXT_RECOVERY")
        self.assertEqual(route_recovery([{"reason": "NUMBER_REVIEW"}]), "SOURCE_AWARE_RECOVERY")
        self.assertEqual(route_recovery([]), "UNFLAGGED_CANDIDATE")

        pages = [[{"text": "RUNNING HEADER"}, {"text": f"Body {i}"}] for i in range(6)]
        self.assertIn("RUNNING HEADER", detect_repeated_running_headers(pages))

    def test_layout_and_quality_gate(self):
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


if __name__ == "__main__":
    unittest.main()
