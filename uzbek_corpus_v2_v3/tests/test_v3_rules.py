import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, "/home/intern/OCRia-nano-1.5-OCR/src")
import v3_rules as V  # noqa: E402


def fx(t, lang="uzbek_latin"):
    return V.apply(t, lang)[0]


def test_backtick_apostrophes_in_prose():
    assert fx("toʻg`ri koʻrsatilishi va aniq o`lchanishi kerak.") == "toʻgʻri koʻrsatilishi va aniq oʻlchanishi kerak."


def test_inline_code_kept():
    assert fx("print('o`k')  `code`") == "print('o`k')  `code`"


def test_row_context_short_paragraph():
    assert fx("Qayrat Anarbay o'g'li Ilmiy rahbar") == "Qayrat Anarbay oʻgʻli Ilmiy rahbar"


def test_homoglyph_word_needs_lexicon():
    assert fx("Beton hajmiy оg'irligi") == "Beton hajmiy ogʻirligi"
    assert fx("Mа'lum") == "Maʼlum"


def test_english_and_math_untouched():
    assert fx("It's seven o'clock.") == "It's seven o'clock."
    assert fx("He said O'Brien was there", "english") == "He said O'Brien was there"
    assert fx("Agar $x'=g'(x)$ bo'lsa") == "Agar $x'=g'(x)$ boʻlsa"


def test_tutuq_lexical():
    assert fx("ma'no va ta'lim, mo'jiza") == "maʼno va taʼlim, moʼjiza"


def test_uppercase_overlapping_pairs():
    assert fx("TO'G'RISIDA") == "TOʻGʻRISIDA"


def test_c1_control_apostrophe():
    assert fx("yanvarning о\x97rtacha harorati") == "yanvarning oʻrtacha harorati"


def test_roman_numerals_and_initials():
    assert fx("кўргошин (ІІ)-сульфат, ХІХ аср", "uzbek_cyrillic") == "кўргошин (II)-сульфат, XIX аср"
    assert fx("Ф.И.І", "uzbek_cyrillic") == "Ф.И.І"
    assert fx("И.І.Каримов", "uzbek_cyrillic") == "И.І.Каримов"


def test_legacy_lexicon_word_level():
    assert fx("іўймай", "uzbek_cyrillic") == "қўймай"
    assert V.fix_legacy("ИІ", "prose", False)[0] == "ИІ"          # 2-letter lexicon hits are not trusted


def test_latex_control_escape():
    assert fx("($\x08eth$) simvoli") == "($\\beth$) simvoli"


def test_idempotent():
    for t in ["toʻg`ri o'zbek", "(ІІ)-оксид", "іўймай ґзбек"]:
        once = fx(t, "uzbek_cyrillic" if any("\u0400" <= c <= "\u04ff" for c in t) else "uzbek_latin")
        assert fx(once, "uzbek_cyrillic" if any("\u0400" <= c <= "\u04ff" for c in once) else "uzbek_latin") == once


def test_mixed_script_words():
    assert fx("Бу оrqали аниqlаш мумкин ва yordамида хизmat қилади", "uzbek_cyrillic") == \
        "Бу орқали аниқлаш мумкин ва ёрдамида хизмат қилади"
    assert fx("Bu usul bilаn hоsil qilinadi, kўrsating") == "Bu usul bilan hosil qilinadi, koʻrsating"
    assert fx("Золотi сторiпки", "uzbek_cyrillic") == "Золотi сторiпки"      # Ukrainian: no lexicon support
    assert fx("Золотi сторiпки", "other") == "Золотi сторiпки"


def test_mixed_script_guards():
    assert fx("кохсън,\\nно:мэрт ва бошқа", "uzbek_cyrillic") == "кохсън,\\nно:мэрт ва бошқа"
    assert fx("Fулом ва бошқа шоирлар ижоди", "uzbek_cyrillic") == "Ғулом ва бошқа шоирлар ижоди"
