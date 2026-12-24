"""Bounded source-grounded recovery for a flagged milestone page."""

import re
from difflib import SequenceMatcher

import jsonschema
import pymupdf

from uzbek_corpus.pipeline.adaptive_thinking import (
    _call_zehnmind_adjudication, adjudicate_ambiguous_section_boundary,
    is_section_boundary_ambiguous, record_thinking_event, verify_adjudicated_decision,
)
from uzbek_corpus.pipeline.milestone_source import source_key
from uzbek_corpus.validators.text_normalizer import detect_corruption, normalize_text

SEMANTIC_FLAGS = frozenset({
    "SEMANTIC_CORRUPTION", "CONTENT_COMPLETENESS_LOSS", "CONTEXTUAL_MIXED_SCRIPT_REVIEW",
    "CYRILLIC_CASE_CORRUPTION_REVIEW", "UZBEK_CYRILLIC_CORRUPTION", "UNKNOWN_CORRUPTION_ANOMALY",
    "INTRA_WORD_MIXED_SCRIPT", "CONTINUITY_MISMATCH", "READING_ORDER_REVIEW",
    "HORIZONTAL_COLUMN_MERGE_REVIEW", "MIXED_LAYOUT_READING_ORDER_CORRUPTION", "AMBIGUOUS_SECTION_BOUNDARY",
    "DICTIONARY_ENTRY_INTERLEAVING", "INCOMPLETE_SENTENCE_START", "NEEDS_CONTEXT",
})
_REPAIR_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "decision": {"enum": ["REPAIR", "UNRESOLVED"]},
        "source_region": {"type": "integer", "minimum": 0, "maximum": 3},
        "text": {"type": "string", "maxLength": 1400},
    },
    "required": ["decision", "source_region", "text"],
}
_REPAIR_VALIDATOR = jsonschema.Draft7Validator(_REPAIR_SCHEMA)
_REPAIR_PROMPT = (
    "Restore the single marked Uzbek OCR block using the PDF image crop and native PDF text. "
    "Consider meaning, word choice, Cyrillic and Latin letters, layout, and sentence continuity. "
    "Return the author's exact wording, numbers, and punctuation for the same region without "
    "rewriting, translating, supplying missing facts, or copying across regions. If the PDF text "
    "layer has minor scan-OCR typos, trust the PDF image crop. Choose UNRESOLVED with empty text "
    "only if the source region is unreadable or cannot be established."
)
_INTRA_WORD_MIXED_RE = re.compile(r"(?:[A-Za-z][А-Яа-яЁёЎўҚқҒғҲҳ]|[А-Яа-яЁёЎўҚқҒғҲҳ][A-Za-z])")


def _native(text):
    return normalize_text(text, block_type="paragraph").strip()


def native_page_matches(page, evidence):
    """Require the same ordered source text, apart from standalone folios."""
    if evidence.get("overlapping_columns") or any(
        b["type"] in {"table", "formula", "code", "poetry"} or "$" in b["text"] for b in page["blocks"]
    ):
        return False
    # Compare punctuation, case and numeric notation as well as words. Normalize
    # spacing and approved apostrophe forms without reordering regions.
    def sequence(parts):
        return re.sub(r"\s+", " ", " ".join(_native(t) for t in parts if not t.strip().isdecimal())).strip()
    draft = sequence(b["text"] for b in page["blocks"])
    native = sequence(r["text"] for r in evidence["regions"])
    return bool(draft and draft == native)


def load_semantic_evidence(pdf_path, physical_page, ocr_context=None):
    """Extract bounded native regions and original neighboring context."""
    with pymupdf.open(pdf_path) as doc:
        page = doc[physical_page - 1]
        regions = []
        for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]:
            lines = block.get("lines", [])
            text = _native("\n".join("".join(s["text"] for s in line["spans"]) for line in lines))
            if text:
                regions.append({"text": text, "bbox": [round(x, 1) for x in block["bbox"]],
                                "bold": bool(lines and all(s["flags"] & 16 for line in lines for s in line["spans"]))})
        headings = [(level, title[:200], n) for level, title, n in doc.get_toc() if 0 < n <= physical_page]
        def body_text(index):
            return "\n".join(block[4].strip() for block in doc[index].get_text("blocks")
                             if block[6] == 0 and not block[4].strip().isdecimal()).strip()

        prior = body_text(physical_page - 2)[-500:] if physical_page > 1 else ""
        following = body_text(physical_page)[:500] if physical_page < len(doc) else ""
        body = [r["bbox"] for r in regions if len(r["text"]) > 45]
        overlap = any(max(a[1], b[1]) + 16 < min(a[3], b[3]) and
                      (a[2] + 12 < b[0] or b[2] + 12 < a[0])
                      for i, a in enumerate(body) for b in body[i + 1:])
        return {"regions": regions, "previous_page_native": prior, "next_page_native": following,
                "neighbor_ocr": ocr_context or {}, "outline": headings[-4:], "page_width": float(page.rect.width),
                "overlapping_columns": overlap, "first_page": physical_page == 1, "last_page": physical_page == len(doc)}


def verify_native_continuity(page, evidence):
    """Resolve clear sentence joins only; a missing or ambiguous side stays open."""
    blocks = page["blocks"]
    first = next((b for b in blocks if b["text"].strip() and not b["text"].strip().isdecimal()), None)
    last = next((b for b in reversed(blocks) if b["text"].strip() and not b["text"].strip().isdecimal()), None)
    if not first or not last:
        return False

    def edge(left, right):
        left, right = left.rstrip(), right.lstrip()
        if not left or not right:
            return None
        if right[0].islower() and left[-1] not in ".!?…»”":
            return True
        if right[0].isupper() and left[-1] in ".!?…":
            return False
        return None

    before = False if evidence.get("first_page") or first["type"] == "heading" else edge(
        evidence["previous_page_native"], first["text"],
    )
    after = False if evidence.get("last_page") else edge(last["text"], evidence["next_page_native"])
    if before is None or after is None:
        return False
    page.update(continues_from_previous=before, continues_to_next=after)
    return True


def _has_draft_defect(text):
    return bool(detect_corruption(text, block_type="paragraph") or _INTRA_WORD_MIXED_RE.search(text))


def _select_region(blocks, regions):
    """Return a changed prose block with independently localizable source evidence."""
    ranked = []
    for i, block in enumerate(blocks):
        text = block["text"]
        if block["type"] != "paragraph" or not 30 <= len(text) <= 1000 or any(c in text for c in "$|\\"):
            continue
        draft_defect = _has_draft_defect(text)
        candidates = []
        for region in regions:
            source = region["text"]
            if not 30 <= len(source) <= 1200 or detect_corruption(source, block_type="paragraph"):
                continue
            if _INTRA_WORD_MIXED_RE.search(source) and not draft_defect:
                continue
            key, source_value = source_key(text), source_key(source)
            if key == source_value:
                candidates = []
                break
            if min(len(key), len(source_value)) < .70 * max(len(key), len(source_value)):
                continue
            ratio = SequenceMatcher(None, key, source_value, autojunk=False).ratio()
            if ratio >= .70:
                candidates.append((ratio, region))
        candidates.sort(key=lambda pair: pair[0], reverse=True)
        if candidates and (len(candidates) == 1 or candidates[0][0] - candidates[1][0] >= .08):
            winner = candidates[0][1]
            if sum(source_key(other["text"]) == source_key(winner["text"]) for other in regions) == 1:
                # Prioritize blocks with detected draft defects over clean blocks whose native text layer has minor noise.
                ranked.append(((1 if draft_defect else 0, candidates[0][0]), i, winner))
    return max(ranked, default=None, key=lambda entry: entry[0])


def recover_semantic_block(*, job_id, doc_sha, page, original, raw_ocr, flags, evidence, crop=None):
    selected = _select_region(page["blocks"], evidence["regions"])
    if not selected:
        return None
    _, index, region = selected
    initial = page["blocks"][index]["text"]
    image_b64 = crop(region["bbox"]) if crop else None
    call = _call_zehnmind_adjudication(
        sys_prompt=_REPAIR_PROMPT, schema=_REPAIR_SCHEMA, validator=_REPAIR_VALIDATOR,
        task_type="semantic_repair", enable_thinking=True,
        user_payload={
            "physical_page": page["page"], "detected_flags": sorted(flags), "draft_block": initial,
            "original_correction": "\n".join(b["text"] for b in original["blocks"])[:1700],
            "current_page_headings": [b["text"][:180] for b in original["blocks"] if b["type"] == "heading"][:6],
            "raw_ocr": raw_ocr[:2000], "native_pdf_region": {"id": 0, **region},
            "context": {k: v for k, v in evidence.items() if k != "regions"},
        }, image_b64=image_b64,
    )
    response = call.get("result") or {}
    repaired_text = _native(response.get("text", ""))
    exact_native = bool(repaired_text and repaired_text == region["text"])
    # When a PDF crop image is supplied, accept image-verified repairs that stay aligned to the
    # source region and introduce no new numbers or corruption.
    allowed_nums = set(re.findall(r"\d+", region["text"])) | set(re.findall(r"\d+", initial))
    repaired_nums = re.findall(r"\d+", repaired_text)
    nums_grounded = all(n in allowed_nums for n in repaired_nums)
    crop_aligned = (
        bool(image_b64)
        and bool(repaired_text)
        and not _has_draft_defect(repaired_text)
        and nums_grounded
        and SequenceMatcher(None, source_key(repaired_text), source_key(region["text"]), autojunk=False).ratio() >= 0.85
        and SequenceMatcher(None, source_key(repaired_text), source_key(initial), autojunk=False).ratio() >= 0.85
    )
    accepted = (
        call["ok"]
        and response.get("decision") == "REPAIR"
        and response.get("source_region") == 0
        and (exact_native or crop_aligned)
    )
    repaired = None
    if accepted:
        blocks = [dict(block) for block in page["blocks"]]
        blocks[index]["text"] = repaired_text
        repaired = {**page, "blocks": blocks}
        verified = verify_adjudicated_decision(
            {"decision": "ACCEPT_CANDIDATE", "source_evidence_sufficient": True}, selected_page_obj=repaired,
            raw_ocr_text=raw_ocr, native_pdf_text="\n".join(r["text"] for r in evidence["regions"]),
        )
        if not verified["approved"]:
            repaired = None
    usage = call["usage"]
    record_thinking_event({
        "job_id": job_id, "document_sha256": doc_sha, "page": page["page"], "task_type": "semantic_repair",
        "thinking_enabled": True, "thinking_mode_used": call["thinking_mode_used"], "model_id": call["model_id"],
        "decision": "SOURCE_MATCH" if repaired else "DEFER", "accepted": bool(repaired),
        "unresolved": not repaired, "error_types": sorted(flags), "latency_sec": call["latency_sec"], **usage,
    })
    return {"page_obj": repaired, "usage": usage, "error": call.get("error"), "source_bbox": region["bbox"],
            "block_index": index, "accepted": bool(repaired), "model_decision": response.get("decision")}


def adjudicate_grounded_heading(*, job_id, doc_sha, page, evidence, source_verdicts):
    """Accept at most one ambiguous heading after independent native layout support."""
    for index, block in enumerate(page["blocks"]):
        key = source_key(block["text"])
        if source_verdicts.get((page["page"], key)) != "uncertain" or not is_section_boundary_ambiguous(block):
            continue
        matches = [r for r in evidence["regions"] if source_key(r["text"]) == key]
        if len(matches) != 1:
            continue
        region = matches[0]
        # Require geometric corroboration. A short printed label is insufficient.
        x0, y0, x1, y1 = region["bbox"]
        lower = [r["bbox"][1] for r in evidence["regions"] if r["bbox"][1] > y1]
        separated = bool(lower and min(lower) - y1 >= 11 and x1 - x0 >= evidence["page_width"] * .18)
        if not separated or re.search(r"\b(?:rasm|jadval|chizma|figure|table|рисунок|таблица)\b", key):
            continue
        decision = adjudicate_ambiguous_section_boundary(
            job_id=job_id, document_sha256=doc_sha, page_id=page["page"], candidate_block=block,
            previous_section_heading=evidence["outline"][-1][1] if evidence["outline"] else "",
            following_text="\n".join(b["text"] for b in page["blocks"][index + 1:index + 3]),
            pdf_outline_nearby=[entry[1] for entry in evidence["outline"]],
            typography_meta={**region, "separated_below": separated, "physical_page": page["page"]},
            log_telemetry=False,
        )
        result = decision["decision"]
        approved = (decision["ok"] and result["source_evidence_sufficient"] and not result["remaining_uncertainty"]
                    and result["is_genuine_section_boundary"] and result["classified_role"] in
                    {"CHAPTER_TITLE", "SECTION_HEADING", "SUBSECTION_HEADING"})
        record_thinking_event({
            "job_id": job_id, "document_sha256": doc_sha, "page": page["page"], "task_type": "section_boundary",
            "thinking_enabled": True, "thinking_mode_used": decision.get("thinking_mode_used"),
            "model_id": decision["model_id"], "decision": "SOURCE_MATCH" if approved else "DEFER",
            "accepted": approved, "unresolved": not approved, "latency_sec": decision["latency_sec"], **decision["usage"],
        })
        return {"heading_key": key, "source_bbox": region["bbox"], "accepted": approved,
                "role": result["classified_role"], "usage": decision["usage"]}
    return None
