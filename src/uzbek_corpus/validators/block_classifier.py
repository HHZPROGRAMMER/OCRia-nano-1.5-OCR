"""18-Class Structural Block Classifier & Hierarchical Section Boundary Detector.

Distinguishes genuine document hierarchy (DOCUMENT_TITLE, CHAPTER_HEADING,
SECTION_HEADING, SUBSECTION_HEADING, APPENDIX_HEADING) from non-boundary
elements (FIGURE_CAPTION, TABLE_CAPTION, FOOTNOTE, RUNNING_HEADER, PAGE_NUMBER,
WATERMARK) so false headings like `11.6-rasm 11.7-rasm` or `11.8-rasm. ...`
NEVER create spurious JSONL section rows.
"""

from __future__ import annotations

import re
from typing import Any

from uzbek_corpus.validators.text_normalizer import (
    detect_poetry_or_columns,
    is_watermark_text,
)

# Canonical 18 structural classes (Section 10)
BLOCK_CLASSES = (
    "DOCUMENT_TITLE",
    "CHAPTER_HEADING",
    "SECTION_HEADING",
    "SUBSECTION_HEADING",
    "PARAGRAPH",
    "POETRY",
    "LIST",
    "FORMULA",
    "TABLE",
    "FIGURE_CAPTION",
    "TABLE_CAPTION",
    "FOOTNOTE",
    "RUNNING_HEADER",
    "PAGE_NUMBER",
    "WATERMARK",
    "APPENDIX_HEADING",
    "BIBLIOGRAPHY",
    "DICTIONARY_ENTRY",
)

SECTION_BOUNDARY_CLASSES = frozenset(
    {
        "CHAPTER_HEADING",
        "SECTION_HEADING",
        "SUBSECTION_HEADING",
        "APPENDIX_HEADING",
        "BIBLIOGRAPHY",
    }
)

NON_BOUNDARY_CAPTION_CLASSES = frozenset(
    {
        "FIGURE_CAPTION",
        "TABLE_CAPTION",
        "FOOTNOTE",
        "RUNNING_HEADER",
        "PAGE_NUMBER",
        "WATERMARK",
    }
)

# Pattern matchers (Uzbek Latin, Uzbek Cyrillic, Russian, English)
_FIGURE_CAPTION_RE = re.compile(
    r"^(?:"
    r"\d+(?:\.\d+)*\s*[-–—.]?\s*(?:rasm|расм|sxema|схема|chizma|чизма|grafik|график|diagramma|диаграмма)\b"
    r"|(?:rasm|расм|рис\.?|fig\.?|figure)\s*№?\s*\d+(?:\.\d+)*\b"
    r")",
    re.IGNORECASE,
)
_MULTI_FIGURE_CAPTION_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\s*[-–—]?\s*(?:rasm|расм)\s*){2,}$",
    re.IGNORECASE,
)
_TABLE_CAPTION_RE = re.compile(
    r"^(?:"
    r"\d+(?:\.\d+)*\s*[-–—.]?\s*(?:jadval|жадвал)\b"
    r"|(?:jadval|жадвал|таблица|табл\.?|table)\s*№?\s*\d+(?:\.\d+)*\b"
    r")",
    re.IGNORECASE,
)
_APPENDIX_RE = re.compile(
    r"^(?:"
    r"(?:\d+|[IVXLCDM]+)\s*[-–—.]?\s*(?:ilova|илова)\b"
    r"|(?:ilova|илова|приложение|appendix)\s*№?\s*(?:\d+|[IVXLCDM]+)?\b"
    r")",
    re.IGNORECASE,
)
_BIBLIOGRAPHY_RE = re.compile(
    r"^(?:foydalanilgan\s+adabiyotlar|adabiyotlar\s+ro[ʻʼ'‘`]?yxati|adabiyotlar|фойдаланилган\s+адабиётлар|адабиётлар|литература|references|bibliography)\b",
    re.IGNORECASE,
)
_CHAPTER_RE = re.compile(
    r"^(?:"
    r"(?:[IVXLCDM]+|\d+)\s*[-–—.]?\s*(?:bob|боб|bo[ʻʼ'‘`]?lim|бўлим|qism|қисм|mavzu|мавзу|глава|раздел|chapter|part)\b"
    r"|(?:bob|боб|bo[ʻʼ'‘`]?lim|бўлим|qism|қисм|глава|раздел|chapter|part)\s+(?:[IVXLCDM]+|\d+)\b"
    r"|(?:kirish|кириш|xulosa|хулоса|mundarija|мундарижа|so[ʻʼ'‘`]?zboshi|сўзбоши|muqaddima|муқаддима)\b"
    r")",
    re.IGNORECASE,
)
_SUBSECTION_RE = re.compile(r"^\d+\.\d+\.\d+\.?\s+[A-ZА-ЯЎҚҒҲ]")
_SECTION_NUM_RE = re.compile(r"^(?:§\s*\d+\.?\s+\S|\d+\.\d+\.?\s+[A-ZА-ЯЎҚҒҲ])")
_LIST_ITEM_RE = re.compile(r"^(?:[-•●▪◦–—]\s+|\d+[.)]\s+|[a-zа-я][.)]\s+)")
_FOOTNOTE_RE = re.compile(r"^(?:\[\d+\]|\*\s+|\d+\s*[).]\s+(?:Qarang|Қаранг|См\.|Ibid|B\.|Стр\.))")
_PAGE_NUM_RE = re.compile(r"^[-—–·•\s]*\d{1,5}[-—–·•.\s]*$")
_DICTIONARY_HEADWORD_RE = re.compile(
    r"^(?:[\u0600-\u06FF\s]+[-—–]\s*)?"
    r"[A-ZА-ЯЎҚҒҲ][A-ZА-ЯЎҚҒҲ\u0301]{2,}(?:\s+[A-ZА-ЯЎҚҒҲ\u0301]{2,})?"
    r"(?:\s*[-—–:,]|\s+(?:м|ж|ср|мн|сов|несов|прил|нареч|глаг|сущ|предл|союз|мест|числ|межд|частица|n|v|adj|adv|prep|conj|pron|ot|sif|rv|fl)\.)"
)
_FRONTMATTER_LABEL_RE = re.compile(
    r"^(?:o[ʻʼ'‘`]?quv\s+nashri|ilmiy\s+nashr|ilmiy-ommabop\s+nashr|adabiy-badiiy\s+nashr|"
    r"ўқув\s+нашри|илмий\s+нашр|учебное\s+издание|научное\s+издание)$",
    re.IGNORECASE,
)
_PURE_MATH_RE = re.compile(
    r"^(?:\$\$[\s\S]+\$\$|\$[^$]+\$|[\s\dA-Za-zα-ωΑ-Ω\\\{\}\(\)\[\]=+\-*/^_·×÷±≤≥≠≈.,;:\uf020-\uf0ff]+)$"
)


def classify_block_role(
    block: dict[str, Any],
    *,
    running_headers: set[str] | None = None,
    page_index: int = 0,
    block_index: int = 0,
    toc_titles: set[str] | None = None,
) -> dict[str, Any]:
    """Classify a single block into one of the 18 canonical structural roles.

    Returns {
        "role": str,
        "legacy_type": str,          # compatible with existing V7 schema
        "reclassified": bool,
        "reason": str | None,
        "is_section_boundary": bool,
    }
    """
    orig_type = (block.get("type") or "paragraph").lower()
    text = (block.get("text") or "").strip()
    running_headers = running_headers or set()
    toc_titles = toc_titles or set()

    if not text:
        return {
            "role": "PARAGRAPH",
            "legacy_type": orig_type,
            "reclassified": False,
            "reason": None,
            "is_section_boundary": False,
        }

    # 1. Artifacts first: Watermark / Page Number / Repeated Running Header
    if is_watermark_text(text):
        return {
            "role": "WATERMARK",
            "legacy_type": orig_type,
            "reclassified": orig_type == "heading",
            "reason": "VERIFIED_WATERMARK",
            "is_section_boundary": False,
        }

    if _PAGE_NUM_RE.fullmatch(text):
        return {
            "role": "PAGE_NUMBER",
            "legacy_type": orig_type,
            "reclassified": orig_type == "heading",
            "reason": "STANDALONE_PAGE_NUMBER",
            "is_section_boundary": False,
        }

    if text in running_headers:
        return {
            "role": "RUNNING_HEADER",
            "legacy_type": orig_type,
            "reclassified": orig_type == "heading",
            "reason": "REPEATED_RUNNING_HEADER",
            "is_section_boundary": False,
        }

    # 2. Explicit Table & Formula blocks
    if orig_type == "table":
        return {
            "role": "TABLE",
            "legacy_type": "table",
            "reclassified": False,
            "reason": None,
            "is_section_boundary": False,
        }

    # 3. Captions MUST override false HEADING classification (Case E: 11.6-rasm, 11.8-rasm, 3-jadval)
    first_line = text.splitlines()[0].strip()
    if _MULTI_FIGURE_CAPTION_RE.match(first_line) or _FIGURE_CAPTION_RE.match(first_line):
        if len(text) <= 260:
            return {
                "role": "FIGURE_CAPTION",
                "legacy_type": "caption",
                "reclassified": orig_type != "caption",
                "reason": "FALSE_HEADING_TO_FIGURE_CAPTION" if orig_type == "heading" else "FIGURE_CAPTION_DETECTED",
                "is_section_boundary": False,
            }

    if _TABLE_CAPTION_RE.match(first_line) and len(text) <= 220:
        return {
            "role": "TABLE_CAPTION",
            "legacy_type": "caption",
            "reclassified": orig_type != "caption",
            "reason": "FALSE_HEADING_TO_TABLE_CAPTION" if orig_type == "heading" else "TABLE_CAPTION_DETECTED",
            "is_section_boundary": False,
        }

    # 4. Formula blocks (or misclassified heading that is actually pure math)
    if orig_type == "formula":
        return {
            "role": "FORMULA",
            "legacy_type": "formula",
            "reclassified": False,
            "reason": None,
            "is_section_boundary": False,
        }

    if orig_type == "heading" and len(text) <= 120 and ("=" in text or "\\" in text) and _PURE_MATH_RE.match(text):
        return {
            "role": "FORMULA",
            "legacy_type": "formula",
            "reclassified": True,
            "reason": "FALSE_HEADING_TO_FORMULA",
            "is_section_boundary": False,
        }

    # 5. Appendix / Bibliography / Chapter / Section / Subsection headings
    if _APPENDIX_RE.match(first_line) and len(text) <= 160:
        return {
            "role": "APPENDIX_HEADING",
            "legacy_type": "heading",
            "reclassified": orig_type != "heading",
            "reason": "APPENDIX_HEADING_DETECTED",
            "is_section_boundary": True,
        }

    if _BIBLIOGRAPHY_RE.match(first_line) and len(text) <= 120:
        return {
            "role": "BIBLIOGRAPHY",
            "legacy_type": "heading",
            "reclassified": orig_type != "heading",
            "reason": "BIBLIOGRAPHY_HEADING_DETECTED",
            "is_section_boundary": True,
        }

    if _CHAPTER_RE.match(first_line) and len(text) <= 180 and "\n" not in text:
        return {
            "role": "CHAPTER_HEADING",
            "legacy_type": "heading",
            "reclassified": orig_type != "heading",
            "reason": "CHAPTER_HEADING_DETECTED",
            "is_section_boundary": True,
        }

    if _SUBSECTION_RE.match(first_line) and len(text) <= 180 and "\n" not in text:
        return {
            "role": "SUBSECTION_HEADING",
            "legacy_type": "heading",
            "reclassified": orig_type != "heading",
            "reason": "SUBSECTION_HEADING_DETECTED",
            "is_section_boundary": True,
        }

    if _SECTION_NUM_RE.match(first_line) and len(text) <= 180 and "\n" not in text:
        return {
            "role": "SECTION_HEADING",
            "legacy_type": "heading",
            "reclassified": orig_type != "heading",
            "reason": "SECTION_HEADING_DETECTED",
            "is_section_boundary": True,
        }

    if first_line in toc_titles:
        return {
            "role": "SECTION_HEADING",
            "legacy_type": "heading",
            "reclassified": orig_type != "heading",
            "reason": "PDF_TOC_VERIFIED_HEADING",
            "is_section_boundary": True,
        }

    # 6. Remaining model-tagged headings: guard against false headings (sentence fragments, lowercase starts, prose lead-ins)
    if orig_type == "heading":
        if _FRONTMATTER_LABEL_RE.match(text) and first_line not in toc_titles:
            return {
                "role": "PARAGRAPH",
                "legacy_type": "paragraph",
                "reclassified": True,
                "reason": "FALSE_HEADING_FRONTMATTER_LABEL",
                "is_section_boundary": False,
            }
        is_prose_sentence = (
            len(text) > 160
            or text.endswith(",")
            or text.endswith(";")
            or text.endswith(":")
            or text[0].islower()
            or (len(text) >= 48 and text.endswith(".") and len(text.split()) >= 6 and not re.match(r"^\d+\s*[-–.]", text))
        )
        if is_prose_sentence:
            return {
                "role": "PARAGRAPH",
                "legacy_type": "paragraph",
                "reclassified": True,
                "reason": "FALSE_HEADING_TO_PARAGRAPH",
                "is_section_boundary": False,
            }
        if page_index == 0 and block_index == 0 and len(text) <= 140:
            return {
                "role": "DOCUMENT_TITLE",
                "legacy_type": "heading",
                "reclassified": False,
                "reason": None,
                "is_section_boundary": False,
            }
        return {
            "role": "SECTION_HEADING",
            "legacy_type": "heading",
            "reclassified": False,
            "reason": None,
            "is_section_boundary": True,
        }

    # 7. Caption / Footnote / List / Poetry / Dictionary Entry / Paragraph
    if orig_type == "caption":
        return {
            "role": "FIGURE_CAPTION",
            "legacy_type": "caption",
            "reclassified": False,
            "reason": None,
            "is_section_boundary": False,
        }

    if orig_type == "footnote" or _FOOTNOTE_RE.match(first_line):
        return {
            "role": "FOOTNOTE",
            "legacy_type": "footnote",
            "reclassified": orig_type != "footnote",
            "reason": None,
            "is_section_boundary": False,
        }

    if orig_type == "poetry" or (orig_type == "paragraph" and detect_poetry_or_columns(text)["is_poetry"]):
        return {
            "role": "POETRY",
            "legacy_type": "poetry",
            "reclassified": orig_type != "poetry",
            "reason": None,
            "is_section_boundary": False,
        }

    if orig_type == "list" or (len(text.splitlines()) >= 2 and sum(1 for ln in text.splitlines() if _LIST_ITEM_RE.match(ln.strip())) >= 2):
        return {
            "role": "LIST",
            "legacy_type": "list",
            "reclassified": orig_type != "list",
            "reason": None,
            "is_section_boundary": False,
        }

    if _DICTIONARY_HEADWORD_RE.match(first_line) and len(text) <= 500:
        return {
            "role": "DICTIONARY_ENTRY",
            "legacy_type": orig_type,
            "reclassified": False,
            "reason": None,
            "is_section_boundary": False,
        }

    return {
        "role": "PARAGRAPH",
        "legacy_type": orig_type if orig_type in {"paragraph", "list", "poetry", "caption", "footnote"} else "paragraph",
        "reclassified": False,
        "reason": None,
        "is_section_boundary": False,
    }


def classify_page_blocks(
    page_obj: dict[str, Any],
    *,
    running_headers: set[str] | None = None,
    page_index: int = 0,
    toc_titles: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Classify all blocks on a page and return enriched blocks + structure summary counts."""
    enriched = []
    counts = {
        "true_section_headings": 0,
        "false_headings_corrected": 0,
        "captions_reclassified": 0,
    }
    for idx, blk in enumerate(page_obj.get("blocks", [])):
        info = classify_block_role(
            blk,
            running_headers=running_headers,
            page_index=page_index,
            block_index=idx,
            toc_titles=toc_titles,
        )
        new_blk = dict(blk)
        new_blk["type"] = info["legacy_type"]
        new_blk["structural_role"] = info["role"]
        new_blk["is_section_boundary"] = info["is_section_boundary"]
        if info["reclassified"]:
            new_blk["reclassification_reason"] = info["reason"]
            if info["reason"] and info["reason"].startswith("FALSE_HEADING"):
                counts["false_headings_corrected"] += 1
            if info["role"] in {"FIGURE_CAPTION", "TABLE_CAPTION"} and (blk.get("type") or "").lower() != "caption":
                counts["captions_reclassified"] += 1
        if info["is_section_boundary"]:
            counts["true_section_headings"] += 1
        enriched.append(new_blk)
    return enriched, counts
