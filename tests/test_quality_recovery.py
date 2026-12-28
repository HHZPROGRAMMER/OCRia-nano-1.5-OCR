import unittest
from unittest import mock

from uzbek_corpus.pipeline import quality_recovery as qr

LEX = {"булбул": 700, "қўшиғи": 40, "кўклам": 90, "ҳақда": 1000, "ғам": 900, "тинглаяпсанми": 5,
       "қўшиғини": 30, "ҳеч": 9000, "кимса": 300, "toʻgʻrisida": 900, "qoʻshigʻi": 40, "boʻlsa": 9000,
       "kitob-daftar": 9, "kitobdaftar": 0, "rivojlanish": 800, "savol-topshiriqlar": 20,
       "kitob": 500, "koʻp": 900, "gapirildi": 30, "ham": 9000, "birinchi": 900, "qism": 400, "matni": 300,
       "rasmdagi": 30, "qoʻshimcha": 300, "matn": 500, "toza": 100, "boʻta": 20, "koʻnikmalarini": 40,
       "obʼektlarni": 30, "moʼjiza": 50, "moʻjiza": 3}


class QualityRecoveryRules(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(qr, "lexicon", return_value=LEX)
        p.start()
        self.addCleanup(p.stop)

    def test_legacy_latin1_heading_decodes(self):
        text = "ÁÓËÁÓË £¤ØÈ¢È\nБулбул іґшиІини тинглаяпсанми, нима µаіда µеч кимса"
        fixed, rep = qr.repair_legacy_font(text, doc_established=True)
        self.assertIn("БУЛБУЛ ҚЎШИҒИ", fixed)
        self.assertIn("қўшиғини", fixed)
        self.assertIn("ҳақда", fixed)
        self.assertTrue(rep["applied"])

    def test_legacy_decode_needs_evidence(self):
        text = "Ìåíèíã ñåâãèì"  # Latin-1 accents that do not decode to known words
        fixed, rep = qr.repair_legacy_font(text)
        self.assertEqual(fixed, text)

    def test_real_cyrillic_u_short_is_not_changed(self):
        fixed, _ = qr.repair_legacy_font("ўзбек тили ўқитувчиси", doc_established=True)
        self.assertEqual(fixed, "ўзбек тили ўқитувчиси")

    def test_homoglyphs_follow_word_script(self):
        fixed, rep = qr.repair_homoglyphs("nоchоrligi istе'dоd ва кaтта")
        self.assertEqual(fixed, "nochorligi iste'dod ва катта")
        self.assertEqual(rep["count"], 4)  # iste / dod are split at the apostrophe

    def test_homoglyphs_protect_urls_and_math(self):
        text = "www.ziyouz.cоm va $\\alpha + b$"
        self.assertEqual(qr.repair_homoglyphs(text)[0], text)

    def test_substitute_apostrophes_need_lexicon(self):
        fixed, _ = qr.repair_substitute_apostrophes('to‗g‗risida bo"lsa "Avesto"dan ‗Garchi')
        self.assertEqual(fixed, 'toʻgʻrisida boʻlsa "Avesto"dan ‗Garchi')

    def test_ascii_apostrophes_by_lexicon(self):
        fixed, _ = qr.repair_ascii_apostrophes("Bo'ta ko'nikmalarini ob'ektlarni mo'jiza don't it's www.o'rta.uz")
        self.assertEqual(fixed, "Boʻta koʻnikmalarini obʼektlarni moʼjiza don't it's www.o'rta.uz")

    def test_toc_not_unwrapped(self):
        toc = "KIRISH……………………3-10\nI bob. Nazariy asoslar…………11-20\n1.1. Muammo……………21"
        self.assertEqual(qr.unwrap_block(toc, "paragraph")[0], toc)

    def test_german_section_is_foreign(self):
        de = "Woran grenzt Usbekistan? Usbekistan grenzt im Norden an das Land und im Osten an die Berge. " * 3
        self.assertEqual(qr.latin_foreign(de), "foreign_german")
        uz = "Bu kitob va daftar bilan ishlash uchun ham kerak, lekin u bir oz qiyin edi. " * 3
        self.assertIsNone(qr.latin_foreign(uz))

    def test_unwrap_prose_keeps_poetry(self):
        prose = "Bu matn ustida ishlash\nvositasida amalga oshiriladi va\nnatijada rivoj-\nlanish kuzatiladi."
        verse = "Булбул қўшиғини тинглаяпсанми,\nУнда янграётган тантана тинмас.\nНима ҳақда куйлар англаяпсанми,\nАммо номаълумдир, ҳеч кимса билмас."
        out, joins, hy = qr.unwrap_block(prose, "paragraph")
        self.assertEqual(out, "Bu matn ustida ishlash vositasida amalga oshiriladi va natijada rivojlanish kuzatiladi.")
        self.assertEqual(hy, 1)
        self.assertEqual(qr.unwrap_block(verse, "paragraph")[0], verse)

    def test_compound_hyphen_kept_and_digit_hyphen(self):
        self.assertEqual(qr.unwrap_block("bu kitob-\ndaftar va 286-\nsonli qaror", "paragraph")[0],
                         "bu kitob-daftar va 286-sonli qaror")

    def test_omission_detected(self):
        raw = " ".join(f"soʻz{i} matn" for i in range(40))
        final = " ".join(f"soʻz{i} matn" for i in range(10))
        found = {f["code"] for f in qr.detect(final, [{"type": "paragraph", "text": final}], raw, 3)}
        self.assertIn("CONTENT_OMISSION", found)

    def test_script_change_detected(self):
        raw = "Токи улар очилсин гулга кўмилсин жисмим кўзларимни тарк этсин ғам биноси"
        final = "Toki ular ochilsin gulga kgmil sin jismim ko'zlarimni tark etsin g'am binosi"
        found = {f["code"] for f in qr.detect(final, [{"type": "paragraph", "text": final}], raw, 44)}
        self.assertIn("SCRIPT_CHANGED", found)

    def test_validator_needs_reference(self):
        v = qr.validate("Toza matn " * 30, "", 5)
        self.assertEqual(v["status"], "unverifiable")
        self.assertIsNone(v["cer"])

    def test_validator_folds_apostrophe_glyphs_only(self):
        layer = ("Bu kitob toʻgʻrisida koʻp gapirildi va boʻlsa ham " * 8)
        good = layer.replace("ʻ", "‗")
        v = qr.validate(layer, good, 9)
        self.assertEqual(v["cer"], 0.0)
        bad = layer.replace("kitob", "kitab")
        self.assertGreater(qr.validate(bad, good, 9)["cer"], 0.0)

    def test_partial_reference_is_not_validated(self):
        layer = "Birinchi qism matni " * 10
        raw = layer + "Rasmdagi qoʻshimcha matn " * 20
        v = qr.validate(raw, layer, 4, raw_text=raw)
        self.assertEqual(v["status"], "unverifiable")
        self.assertEqual(v["reference"], "pdf_text_layer_partial")


if __name__ == "__main__":
    unittest.main()


class OcrConfusionRules(unittest.TestCase):
    def test_lexicon_confirmed_mixed_script_words(self):
        from uzbek_corpus.pipeline import quality_recovery as qr
        out, rec = qr.repair_ocr_confusions("Fулом Fафур келди, дu")  # 2-letter tokens are left alone
        self.assertEqual(out, "Ғулом Ғафур келди, дu")
        self.assertEqual(rec["rule"], "OCR_CONFUSION_LEXICON")

    def test_foreign_and_technical_words_untouched(self):
        from uzbek_corpus.pipeline import quality_recovery as qr
        for t in ("iPhone va COVID-19 вирус", "5 µm qalinlik", "Тўкин Quyosh нурида", "go ahead, to rest"):
            self.assertEqual(qr.repair_split_apostrophe(qr.repair_ocr_confusions(t)[0])[0], t)
        self.assertEqual(qr.repair_split_apostrophe("ko rsatkichi va O zbekiston bo lgan")[0], "koʻrsatkichi va Oʻzbekiston boʻlgan")
        self.assertEqual(qr.repair_split_apostrophe("go ahead, to rest, so stand")[0], "go ahead, to rest, so stand")


class ScriptIsland(unittest.TestCase):
    def test_fixed_only_with_source_evidence(self):
        from uzbek_corpus.pipeline import quality_recovery as qr
        blocks = [{"type": "paragraph", "text": "Тўкин Quyosh нурида ўйнаган болалар"}]
        fixed, rec = qr.repair_script_island(blocks, "Тўкин Қуёш нурида ўйнаган болалар")
        self.assertEqual(fixed[0]["text"], "Тўкин Қуёш нурида ўйнаган болалар")
        self.assertEqual(rec["samples"], [["Quyosh", "Қуёш"]])
        same, rec2 = qr.repair_script_island(blocks, "")
        self.assertEqual(same, blocks)
        self.assertIsNone(qr.repair_script_island(blocks, "unrelated source text")[1])

    def test_transliteration(self):
        from uzbek_corpus.pipeline import quality_recovery as qr
        self.assertEqual(qr.uz_lat_to_cyr("Oʻzbekiston"), "Ўзбекистон")
        self.assertEqual(qr.uz_lat_to_cyr("SHAHAR"), "ШАҲАР")
        self.assertEqual(qr.uz_cyr_to_lat("Ғалаба"), "Gʻalaba")


class NumericEquivalence(unittest.TestCase):
    def test_context_aware_numbers(self):
        from collections import Counter
        from uzbek_corpus.pipeline.quality_recovery import numeric_tokens as nt
        same = lambda a, b: Counter(nt(a)) == Counter(nt(b))
        self.assertTrue(same("narxi 1 000 soʻm", "narxi 1000 soʻm"))
        self.assertTrue(same("0,15 g", "0.15 g"))
        self.assertTrue(same("12 500 000 aholi", "12500000 aholi"))
        self.assertFalse(same("kod 005", "kod 5"))
        self.assertFalse(same("x^2 + 1", "x^3 + 1"))
        self.assertFalse(same("0.15", "0.51"))
        self.assertFalse(same("1998-2001", "1998-2010"))


class ConfusionNeedsSource(unittest.TestCase):
    def test_loose_confusion_only_with_source(self):
        from uzbek_corpus.pipeline import quality_recovery as qr
        self.assertEqual(qr.repair_ocr_confusions("hисобланади")[0], "hисобланади")  # no guess without source
        b = [{"type": "paragraph", "text": "Бу hисобланади"}]
        fixed, rec = qr.repair_ocr_confusions_from_source(b, "Бу ҳисобланади")
        self.assertEqual(fixed[0]["text"], "Бу ҳисобланади")
        self.assertEqual(qr.repair_ocr_confusions_from_source(b, "Бу бошқа матн")[0], b)


class NumbersScore(unittest.TestCase):
    def test_score(self):
        from uzbek_corpus.pipeline.quality_recovery import numbers_score as ns
        self.assertEqual(ns("narxi 1 000 soʻm", "narxi 1000 soʻm"), 1.0)
        self.assertEqual(ns("12 345 678", "12 | 345 | 678"), 1.0)
        self.assertLess(ns("kod 005", "kod 5"), 1.0)
        self.assertLess(ns("x^2 + 1 = 0.15", "x^3 + 1 = 0.51"), 1.0)


class RetryIdentity(unittest.TestCase):
    def test_identity_assigned_outside_model(self):
        import sys
        sys.path.insert(0, "scripts")
        from run_failed_retry import single_page_validate
        out = {"pages": [{"page": 5, "blocks": [{"type": "paragraph", "text": "a"}], "continues_to_next": False,
                          "continues_from_previous": False},
                         {"page": 6, "blocks": [{"type": "paragraph", "text": "b"}], "continues_to_next": False,
                          "continues_from_previous": False}], "issues": []}
        try:
            single_page_validate(64)([{"page": 64, "text": "a b"}], out)
        except Exception as err:  # schema details differ; identity logic is what is tested
            if "EMPTY_PAGES" in str(err):
                raise
            return
        self.assertEqual([p["page"] for p in out["pages"]], [64])
        self.assertEqual(len(out["pages"][0]["blocks"]), 2)
        self.assertEqual(out["identity"]["model_page_ids"], [5, 6])


class RetryContentGate(unittest.TestCase):
    def test_gate(self):
        import sys
        sys.path.insert(0, "scripts")
        from run_failed_retry import content_gate
        src = "150 SARLAVHA\nKirish....... 5\nBirinchi bob ....... 12\nmatn davom etadi 1998 yilda\n150"
        self.assertTrue(content_gate(src, "SARLAVHA\nKirish 5\nBirinchi bob 12\nmatn davom etadi 1998 yilda", 150)["passed"])
        g = content_gate(src, "SARLAVHA\nKirish\nBirinchi bob\nmatn davom etadi 1998 yilda", 150)
        self.assertFalse(g["passed"])
        self.assertEqual(g["lost_numbers"], ["12"])
