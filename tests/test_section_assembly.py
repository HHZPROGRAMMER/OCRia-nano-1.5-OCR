import unittest

from uzbek_corpus.pipeline import section_assembly as A


def rec(page, blocks, status="validated", **kw):
    return {"page": page, "status": status, "method": "deterministic", "found": [], "validation": {"residual": []},
            "blocks": [{"type": t, "text": x} for t, x in blocks], "language": "uzbek_latin", **kw}


class Assembly(unittest.TestCase):
    def test_cross_page_sentence_and_sections(self):
        recs = {326: rec(326, [("heading", "1. Kirish"), ("paragraph", "Bu matn sahifa oxirida qulogʻiga kirmay")]),
                327: rec(327, [("paragraph", "qoldi, Karim faqat bugun emas edi."), ("heading", "2. Asosiy qism"),
                               ("paragraph", "Ikkinchi boʻlim matni shu yerda tugaydi.")])}
        secs, pages, stats = A.assemble_document("d", {326: "active", 327: "active"}, recs, "x.pdf", "S")
        self.assertEqual(len(secs), 2)
        self.assertIn("kirmay qoldi, Karim", secs[0]["text"])
        self.assertEqual(secs[0]["page_ids"], [326, 327])
        self.assertEqual(secs[0]["tier"], "accepted")
        self.assertEqual(stats["CROSS_PAGE_SENTENCE_JOIN"], 1)
        self.assertNotIn("[", secs[0]["text"])

    def test_missing_page_holds_neighbours_never_bridges(self):
        recs = {1: rec(1, [("heading", "Bob"), ("paragraph", "Matn davom etadi va")]),
                3: rec(3, [("paragraph", "keyingi sahifada tugaydi."), ("heading", "Yangi boʻlim"), ("paragraph", "Toʻliq matn.")])}
        secs, _, _ = A.assemble_document("d", {1: "active", 2: "missing", 3: "active"}, recs, "x.pdf", "S")
        tiers = [(s["page_ids"], s["tier"]) for s in secs]
        self.assertEqual(tiers, [([1], "held"), ([3], "held"), ([3], "accepted")])
        self.assertFalse(any("va keyingi" in s["text"] for s in secs))

    def test_frozen_boundary_and_hierarchy(self):
        recs = {5: rec(5, [("heading", "I BOB. Tarix"), ("heading", "1.1. Qadimgi davr"), ("paragraph", "Matn.")]),
                6: rec(6, [("paragraph", "Davomi bor")])}
        secs, _, _ = A.assemble_document("d", {4: "frozen", 5: "active", 6: "active", 7: "frozen"}, recs, "x.pdf", "S")
        self.assertEqual(secs[0]["chapter"], "I BOB. Tarix")
        self.assertEqual(secs[0]["subsection"], "1.1. Qadimgi davr")
        self.assertEqual(secs[0]["tier"], "cross_boundary")  # continues onto frozen page 7

    def test_table_merge_and_formula(self):
        recs = {1: rec(1, [("table", "| A | B |\n|---|---|\n| 1 | 2 |")]),
                2: rec(2, [("table", "| A | B |\n|---|---|\n| 3 | 4 |"), ("formula", "\\int_a^b f(x)\\,dx")])}
        secs, _, stats = A.assemble_document("d", {1: "active", 2: "active"}, recs, "x.pdf", "S")
        self.assertIn("| 1 | 2 |\n| 3 | 4 |", secs[0]["text"])
        self.assertEqual(secs[0]["text"].count("| A | B |"), 1)
        self.assertIn("$$\n\\int_a^b f(x)\\,dx\n$$", secs[0]["text"])

    def test_critical_page_quarantines_and_soft_page_reviews(self):
        bad = rec(1, [("paragraph", "Matn qismi yoʻqolgan sahifa.")], status="unresolved",
                  found=[{"code": "CONTENT_OMISSION", "severity": "critical"}])
        secs, _, _ = A.assemble_document("d", {1: "active"}, {1: bad}, "x.pdf", "S")
        self.assertEqual((secs[0]["tier"], secs[0]["tier_reasons"]), ("quarantine", ["CONTENT_OMISSION"]))
        soft = rec(1, [("paragraph", "Skanerlangan sahifa matni.")], status="unverifiable")
        self.assertEqual(A.assemble_document("d", {1: "active"}, {1: soft}, "x.pdf", "S")[0][0]["tier"], "review_required")

    def test_running_number_line(self):
        self.assertTrue(A.is_running_number_line("Нев — Ней 5", 5))
        self.assertTrue(A.is_running_number_line("8 Heo Heo", 8))
        self.assertFalse(A.is_running_number_line("5 BOB. Yangi davr", 5))


if __name__ == "__main__":
    unittest.main()


class RawModeTest(unittest.TestCase):
    def test_raw_mode_keeps_text_exact(self):
        from uzbek_corpus.pipeline import section_assembly as SA
        decomposed = "Bo\u02bblim o\u0301qish"  # combining accent: NFC would change it
        recs = {1: {"status": "raw", "found": [], "blocks": [
                    {"type": "heading", "text": "1-bob. Kirish"},
                    {"type": "paragraph", "text": decomposed + " davom etadi"},
                    {"type": "formula", "text": "\\frac{a}{b} = c"}]}}
        secs, _, stats = SA.assemble_document("d" * 64, {1: "active"}, recs, None, None, raw=True)
        self.assertIn(decomposed, secs[0]["text"])
        self.assertIn("\\frac{a}{b} = c", secs[0]["text"])
        self.assertNotIn("$$", secs[0]["text"])
        self.assertIn("_removed", stats)
