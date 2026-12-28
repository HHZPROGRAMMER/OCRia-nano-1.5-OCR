import re
import sys
import unittest

sys.path.insert(0, "/home/intern/Uzbek_Corpus_V2_Improvement/scripts")
import v2_rules as R  # noqa: E402

PROSE = ("O'zbekiston Respublikasi ta'lim tizimi haqida ma'lumot beriladi va bu bo'limda asosiy tushunchalar "
         "ko'rib chiqiladi hamda misollar bilan izohlanadi.")


def digits(s):
    return re.findall(r"\d", s)


class RulesTest(unittest.TestCase):
    def test_apostrophes_contextual(self):
        out = R.repair_row(PROSE)["text"]
        self.assertIn("Oʻzbekiston", out)
        self.assertIn("taʼlim", out)
        self.assertIn("maʼlumot", out)
        self.assertIn("boʻlimda", out)

    def test_foreign_contraction_and_quotes_preserved(self):
        t = 'He said "don\'t stop" and O\'Brien agreed, ushbu matnda inglizcha iqtibos keltirilgan va izohlanadi.'
        out = R.repair_row(t)["text"]
        self.assertIn("don't", out)
        self.assertIn("O'Brien", out)
        self.assertIn('"don', out)

    def test_double_quote_as_apostrophe(self):
        out = R.repair_row('Bu o"zbek tilidagi ma"no haqida yozilgan uzun jumla bo"lib, unda ko"p misollar keltiriladi.')["text"]
        self.assertIn("oʻzbek", out)
        self.assertIn("maʼno", out)

    def test_formula_table_code_untouched(self):
        t = ("$$\n\\frac{a'}{b} = c''  \\quad  x   y\n$$\n\n| A  | B |\n|---|---|\n| o'q | 12 345 |\n\n"
             "```\nprint('o'zbek')\n```")
        out = R.repair_row(t)["text"]
        self.assertEqual(out, t)

    def test_inline_math_protected(self):
        t = "Funksiya $f'(x) = 2x$ bo'lsa, hosila topiladi va natija tekshiriladi hamda izohlanadi."
        out = R.repair_row(t)["text"]
        self.assertIn("$f'(x) = 2x$", out)
        self.assertIn("boʻlsa", out)

    def test_digits_never_change(self):
        t = PROSE + "\n\n12 345 va 3,14 hamda 2-bob 1.2-§ 1990-yil  sahifa\n\n| 1 | 2 |\n|---|---|\n| 3 | 4 |"
        self.assertEqual(digits(R.repair_row(t)["text"]), digits(t))

    def test_homoglyph(self):
        out = R.repair_row("Bu kоmponеnt ortiqcha ushlaydi va eritmaga quyilganda qaynash temperaturasi pasayadi.")["text"]
        self.assertIn("komponent", out)
        self.assertFalse(re.search(r"[\u0400-\u04ff]", out))

    def test_uzbek_cyrillic_untouched(self):
        t = "Ўзбекистон Республикаси қонунчилиги ҳақида маълумот берилади ва бу бўлимда ғоялар кўриб чиқилади."
        self.assertEqual(R.repair_row(t, "uzbek_cyrillic")["text"], t)

    def test_hard_wrap_and_hyphen(self):
        t = ("Bu matn sahifada uzilgan qatorlardan iborat bo'lib, mazmuni bitta paragrafga tegishli bo'lgan\n"
             "jumlalarni o'z ichiga oladi va ularni qayta birlashtirish kerak bo'ladi, chunki mat-\n"
             "nning davomi keyingi qatorda keladi va o'quvchi uchun yaxlit ko'rinishda bo'lishi lozim.")
        out = R.repair_row(t)["text"]
        self.assertNotIn("\n", out)

    def test_poetry_untouched(self):
        t = "Tong otdi, quyosh chiqdi,\nQushlar sayradi bog'da,\nGullar ochildi yana,\nShodlik to'ldi ko'nglimda."
        out = R.repair_row(t)["text"]
        self.assertEqual(out.count("\n"), 3)

    def test_page_number_and_duplicate(self):
        p = PROSE.replace("O'", "Oʻ")
        t = f"{p}\n\n47\n\n{p} Davomi.\n\n{p} Davomi."
        r = R.repair_row(t, page_end=50)
        reasons = [x["reason"] for x in r["removed"]]
        self.assertIn("STANDALONE_PAGE_NUMBER", reasons)
        self.assertIn("CONSECUTIVE_DUPLICATE_PARAGRAPH", reasons)

    def test_leak_detected(self):
        r = R.repair_row(PROSE + '\n\nMatn davom etadi "blocks": [{"type": "paragraph", "text": "x"}] va yana bir necha so\'z')
        self.assertTrue(any(f["code"] == "PROCESSING_METADATA_LEAK" for f in r["fragments"]))

    def test_idempotent(self):
        samples = [PROSE, 'Bu o"zbek tili ma"no bilan.\nQator davom etadi va tugaydi shu yerda albatta.',
                   "Bu kоmponеnt  ortiqcha   ushlaydi.\u200b", "Ўзбекистон\u00ad Республикаси"]
        for s in samples:
            once = R.repair_row(s)["text"]
            self.assertEqual(R.repair_row(once)["text"], once, s)

    def test_json_escaped_latex_restored(self):
        t = "$$\n\\upsilon = \\frac{a}{1 + \x0crac{b}{c}} + \x08eta + \theta_0 \\cdot \nabla f\n$$"
        out = R.repair_row(t)["text"]
        self.assertIn("\\frac{b}{c}", out)
        self.assertIn("\\beta", out)
        self.assertNotIn("\x0c", out)
        self.assertIn("\\nabla f", out)

    def test_cp1251_mojibake(self):
        out = R.repair_row("Ê òåìå 13. «×àñòè òåëà ÷åëîâåêà».", "uzbek_cyrillic")["text"]
        self.assertIn("К теме 13", out)
        self.assertIn("Части тела человека", out)

    def test_french_accents_untouched(self):
        t = "Le café est très célèbre à Paris, et l'école élémentaire se trouve près du théâtre."
        self.assertEqual(R.repair_row(t, "foreign_french")["text"], t)

    def test_symbol_pua_decoded_digits_preserved(self):
        t = "Burchak \uf061 = 30\u00b0 va \uf06d = 0,5 boʻlganda kuch hisoblanadi hamda natija tekshiriladi."
        r = R.repair_row(t)
        self.assertIn("α = 30", r["text"])
        self.assertIn("μ = 0,5", r["text"])

    def test_tall_delimiter_pua_left_for_visual(self):
        t = "Matritsa \uf0e6 1 2 \uf0f6 koʻrinishida yoziladi va determinant hisoblanadi hamda tekshiriladi."
        self.assertIn("\uf0e6", R.repair_row(t)["text"])

    def test_final_apostrophe_pass(self):
        t, n = R.final_apostrophe_pass("Darslikning qo'lyozmasi va to'g'ri yo'l, mo'jiza, ma'no hamda G'afur G'ulom.")
        self.assertEqual(t, "Darslikning qoʻlyozmasi va toʻgʻri yoʻl, moʼjiza, maʼno hamda Gʻafur Gʻulom.")
        self.assertEqual(R.final_apostrophe_pass(t)[1], 0)
        self.assertEqual(R.final_apostrophe_pass("He said o'clock to O'Brien and Rock'n'roll.")[1], 0)
        self.assertEqual(R.final_apostrophe_pass("$$x'=g'(x)$$")[1], 0)

    def test_heading_candidates(self):
        t = "2-bob. Kimyoviy reaksiyalar\n\n" + PROSE + "\n\n2.1. Reaksiya tezligi\n\n" + PROSE
        self.assertEqual([h["level"] for h in R.heading_candidates(t)], [1, 3])


if __name__ == "__main__":
    unittest.main()
