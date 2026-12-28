import unittest

from uzbek_corpus.loop_detection import detect_loop
from uzbek_corpus.qwen_client import has_true_degeneration_loop


class LoopDetection(unittest.TestCase):
    TOC = 'etish' + '.' * 108 + '   151"},{"type":"heading","text":"Birinchi tibbiy yordam'

    def test_toc_leader_was_false_positive_and_now_passes(self):
        self.assertEqual(has_true_degeneration_loop(self.TOC), "PHRASE_REPETITION_LOOP")  # old behaviour
        self.assertIsNone(detect_loop(self.TOC))

    def test_real_dictionary_loop_still_detected(self):
        loop = '"text": "' + "пОвЁРҲ ННОСТН/ЫИ, -ая, -ое " * 12
        self.assertEqual(detect_loop(loop, source="пОвЁРҲ ННОСТН/ЫИ, -ая, -ое поверхность"), "MULTIWORD_PHRASE_LOOP")

    def test_source_supported_refrain_is_excused(self):
        refrain = "Ватан, Ватан, она юртим, " * 6
        self.assertIsNone(detect_loop("Шеър: " + refrain + " тугади. Шоир бу сатрларни ёшлигида ёзган, кейин китобга киритган ва нашр этган.", source=refrain))
        self.assertEqual(detect_loop("Шеър: " + refrain + " тугади. Шоир бу сатрларни ёшлигида ёзган, кейин китобга киритган ва нашр этган.", source="Ватан, Ватан, она юртим,"),
                         "MULTIWORD_PHRASE_LOOP")

    def test_whitespace_runaway_and_latex_quad(self):
        self.assertEqual(detect_loop('"}]}], "' + " \t\n" * 60), "WHITESPACE_RUNAWAY_LOOP")
        self.assertIsNotNone(detect_loop("\\\\begin{aligned} " + "\\\\qquad" * 30))

    def test_indented_poetry_is_not_whitespace_loop(self):
        poem = "\\n".join("          " + "Булбул қўшиғини тинглаяпсанми," for _ in range(8))
        self.assertIsNone(detect_loop(poem, source=poem))


if __name__ == "__main__":
    unittest.main()


class LoopDetectionMisses(unittest.TestCase):
    def test_real_loops_from_replay_are_caught(self):
        for t in ('ъектов x , где x = ( x x ) , i =1 ' + "pi" * 60,
                  '"text":"' + "C" * 60 + '"} and more text after the loop to pass the length floor ok',
                  '"text": "N00000000 ' + "0" * 60 + '500000000000000000000000000000000000000000000 end of row',
                  "&&\\\\n" * 60, "=\\n" * 80, " | | | | |\\n" * 80):
            self.assertIsNotNone(detect_loop(t), t[:40])

    def test_table_header_rule_allowed(self):
        self.assertIsNone(detect_loop("| A | B |\\n" + "|---" * 24 + "|\\n| 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |"))
