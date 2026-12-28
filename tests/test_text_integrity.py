import json
import tempfile
import unittest
from pathlib import Path

from uzbek_corpus.storage import atomic_json
from uzbek_corpus.text_integrity import output_unicode_problems, sanitize_input_text

# Shape of the real 2026-12-26 10:21 failure (job b42cad7d..., ziyonet_120212 p35): a LaTeX
# backslash was mis-escaped by the model and decoded as an unpaired surrogate.
REAL_FRAGMENT = '{"pages": [{"page": 35, "blocks": [{"type": "formula", "text": "\\\\text{O}^{-} \\\\\\udddd\\\\\\\\text{C}_{2}"}]}]}'


class TextIntegrity(unittest.TestCase):
    def test_real_failure_is_detected_before_persisting(self):
        obj = json.loads(REAL_FRAGMENT)
        probs = output_unicode_problems(obj)
        self.assertEqual(probs[0]["codepoint"], "U+DDDD")
        self.assertIn("pages[0].blocks[0].text", probs[0]["path"])
        with tempfile.TemporaryDirectory() as d:  # this is the write that crashed the worker
            with self.assertRaises(UnicodeEncodeError):
                atomic_json(Path(d) / "result.json", obj)
            self.assertEqual(list(Path(d).iterdir()), [])  # no partial file left

    def test_valid_surrogate_pair_is_fine(self):
        self.assertEqual(output_unicode_problems(json.loads('{"t": "\\ud83c\\udf89 ok"}')), [])

    def test_input_sanitation_is_recorded(self):
        out, changes = sanitize_input_text("a\udcffb\x00c\tq")
        self.assertEqual(out, "a\ufffdb\ufffdc\tq")
        self.assertEqual([c["kind"] for c in changes], ["UNPAIRED_SURROGATE", "CONTROL_CHARACTER"])
        self.assertEqual(sanitize_input_text("Ўзбек  тили\n")[1], [])


if __name__ == "__main__":
    unittest.main()
