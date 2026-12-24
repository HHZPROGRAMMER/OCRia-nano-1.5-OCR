"""Chemical Content Classification, Fragmented Structure Detection & Validation.

Distinguishes 13 chemical region/content classes:
  - CHEMISTRY_PROSE
  - MOLECULAR_FORMULA
  - STRUCTURAL_FORMULA
  - SKELETAL_MOLECULAR_STRUCTURE
  - CHEMICAL_REACTION_SCHEME
  - REACTION_ARROW
  - CHEMICAL_EQUATION_LABEL
  - COMPOUND_IDENTIFIER
  - REACTION_CONDITION
  - CATALYST
  - REAGENT
  - CHEMICAL_TABLE
  - CHEMICAL_DIAGRAM_CAPTION

Detects OCR-fragmented molecular structure diagrams where embedded skeletal drawings
collapse into disconnected atom/group/Roman-numeral `[FORMULA]` blocks such as:
  `H`, `OH`, `OH H`, `HNO_3`, `H_2O \\quad 0`, `NH, \\quad NOH`, `I`, `III`, `COOH`
and prevents them from silently entering the CPT JSONL dataset.
"""

from __future__ import annotations

import re
from typing import Any

CHEMICAL_REGION_CLASSES = (
    "CHEMISTRY_PROSE",
    "MOLECULAR_FORMULA",
    "STRUCTURAL_FORMULA",
    "SKELETAL_MOLECULAR_STRUCTURE",
    "CHEMICAL_REACTION_SCHEME",
    "REACTION_ARROW",
    "CHEMICAL_EQUATION_LABEL",
    "COMPOUND_IDENTIFIER",
    "REACTION_CONDITION",
    "CATALYST",
    "REAGENT",
    "CHEMICAL_TABLE",
    "CHEMICAL_DIAGRAM_CAPTION",
)

# Chemistry prose vocabulary (Uzbek Latin/Cyrillic + organic/inorganic terminology)
_CHEM_PROSE_RE = re.compile(
    r"\b(?:izatin|indigo|pirazol\w*|imidazol\w*|oksazol\w*|tiazol\w*|azollar|geterotsiklik|geteroatom\w*|"
    r"lakton\w*|imid\b|gidrazin\w*|fenil\w*|kislota\w*|ishqor\w*|oksidlan\w*|qaytaril\w*|sintez\w*|"
    r"molekul\w*|reaksiya\w*|katalizator\w*|halqa\w*|efir\w*|spirt\w*|keton\w*|aldegid\w*|amin\w*|"
    r"aromatik|benzol\w*|karboksil\w*|radikal\w*|valent\w*|izomer\w*|polimer\w*|tuzilish\w*|"
    r"изатин|индиго|пиразол\w*|имидазол\w*|оксазол\w*|тиазол\w*|гетероцикл\w*|кислота\w*|реакция\w*)\b",
    re.IGNORECASE,
)

# Isolated atom/functional-group/fragment tokens misclassified as standalone [FORMULA]
_ISOLATED_ATOM_OR_GROUP_RE = re.compile(
    r"^(?:\$\$?|\s)*(?:"
    r"H|O|N|S|C|P|Cl|Br|I|F|OH|HO|NH|NH_?2|NH_?3|NOH|COOH|CHO|CN|CO|NO|CH_?2|CH_?3|R|Ar|Ph|Me|Et|"
    r"OH\s+H|H\s+OH|H\s+O|O\s+H|NH\s+H|H\s+NH|"
    r"[A-Z][a-z]?(?:_?\d)?(?:\s*\\quad\s*(?:[A-Z][a-z]?(?:_?\d)?|0|OH|NOH|NH,?|CH,?|-?H\d?O?))+"
    r")(?:\$\$?|\s)*$"
)
_ROMAN_COMPOUND_ID_RE = re.compile(r"^(?:\$\$?|\s)*(?:I|II|III|IV|V|VI|VII|VIII|IX|X)(?:\$\$?|\s)*$")
_REACTION_ARROW_RE = re.compile(r"(?:\\xrightarrow|\\xleftarrow|\\rightleftharpoons|\\leftrightarrow|\\rightarrow|\\leftarrow|⟶|⇌|→|←|⇄)")
_SIMPLE_MOL_FORMULA_RE = re.compile(
    r"\$(?:H_2O|HNO_3|CO_2|H_2SO_4|HCl|NaOH|KOH|NH_3|NH_4\^?\+?|SO_4\^?\{?2-\}?|O_2|N_2|H_2|Cl_2|CH_4|C_6H_6|C_2H_5OH)\$"
    r"|\b(?:H_2O|HNO_3|CO_2|H_2SO_4|NH_4\^?\+|SO_4\^?\{?2-\}?|NH-CH_2-COOH)\b"
)
_STRUCTURAL_FORMULA_RE = re.compile(
    r"(?:CH_?3|CH_?2|NH|C_6H_5|COOH|OH|CHO|CO)\s*[-–=≡]\s*(?:CH_?2|CH_?3|NH|COOH|CO|OH|C\b|N\b|O\b)"
)
_SMILES_TAG_RE = re.compile(
    r"\bSMILES(?:\s*\([^)]{1,30}\))?\s*:\s*`?([A-Za-z0-9@+\-\[\]\(\)\\\/=#$%.*]+)`?",
    re.IGNORECASE,
)
_ENGLISH_VISION_META_RE = re.compile(
    r"\b(?:the\s+image\s+shows|top\s+row\s*:|bottom\s+row\s*:|left\s+form\s*:|right\s+form\s*:|5-membered\s+lactam|benzene\s+ring\s+with)\b",
    re.IGNORECASE,
)
_CHEM_COND_RE = re.compile(r"(?:\[O\]|\[H\]|-H_?2O|\+H_?2O|-CO_?2|t\s*°C|hν|kat\.?|katalizator)", re.IGNORECASE)
_CHEM_CAPTION_RE = re.compile(r"^\d+(?:\.\d+)*\s*[-–.]?\s*(?:sxema|reaksiya|rasm|jadval)\b", re.IGNORECASE)
_REACTION_TAG_RE = re.compile(r"\(\d+(?:\.\d+)?\)\s*$")
_FRAGMENTED_FORMULA_GARBLE_RE = re.compile(
    r"(?:H_?2O\s*\\quad\s*0|NH,\s*\\quad\s*NOH|NH\s*\\quad\s*CH,|\\quad\s*-H1O|ти2зол)"
)
_MALFORMED_CHEM_TYPO_RE = re.compile(
    r"(?:\bHNNO_?3\b|\bH1O\b|\bHHO\b|\bCCO_?2\b|\bindig\b(?![a-z]))"
)


def validate_smiles_syntax(smiles: str) -> tuple[bool, list[str]]:
    """Lightweight deterministic SMILES structural syntax validator (does not require RDKit).
    Checks balanced parentheses, bracketed atoms, and matched ring-closure digits.
    Note: syntactic validity is supporting evidence only — never a substitute for source verification!
    """
    errs = []
    s = (smiles or "").strip()
    if not s or len(s) < 2:
        return False, ["EMPTY_SMILES"]

    # Check balanced (...) and [...]
    p_depth = 0
    b_depth = 0
    ring_counts: dict[str, int] = {}
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "[":
            b_depth += 1
        elif ch == "]":
            b_depth -= 1
            if b_depth < 0:
                errs.append("UNBALANCED_SMILES_BRACKETS")
                break
        elif b_depth == 0:
            if ch == "(":
                p_depth += 1
            elif ch == ")":
                p_depth -= 1
                if p_depth < 0:
                    errs.append("UNBALANCED_SMILES_PARENS")
                    break
            elif ch == "%" and i + 2 < len(s) and s[i + 1:i + 3].isdigit():
                rk = s[i + 1:i + 3]
                ring_counts[rk] = ring_counts.get(rk, 0) + 1
                i += 2
            elif ch.isdigit():
                ring_counts[ch] = ring_counts.get(ch, 0) + 1
        i += 1

    if p_depth != 0:
        errs.append("UNBALANCED_SMILES_PARENS")
    if b_depth != 0:
        errs.append("UNBALANCED_SMILES_BRACKETS")
    unclosed_rings = [k for k, v in ring_counts.items() if v % 2 != 0]
    if unclosed_rings:
        errs.append(f"UNCLOSED_SMILES_RINGS:{','.join(sorted(unclosed_rings))}")
    if not re.search(r"[CNOSPFIBrcnosp]", s):
        errs.append("NO_ORGANIC_ATOMS_IN_SMILES")
    # Reject plain alphabetic words or bare Roman numerals masquerading as SMILES
    if re.fullmatch(r"\(?[IVX]+\)?", s) or re.fullmatch(r"[a-z]{4,}", s):
        errs.append("NON_SMILES_TEXT_TOKEN")
    # Reject invalid bracketed double bond like `=[O]` or invalid ring syntax
    if re.search(r"=\[[A-Z]\]", s):
        errs.append("MALFORMED_BRACKET_ATOM")

    return (len(errs) == 0), sorted(set(errs))


def classify_chemical_block(block: dict[str, Any], *, in_chemistry_context: bool = False) -> str | None:
    """Classify a block into one of the 13 canonical chemical region classes, or None if non-chemical."""
    btype = (block.get("type") or "paragraph").lower()
    txt = (block.get("text") or "").strip()
    if not txt:
        return None

    if btype == "table" and (_CHEM_PROSE_RE.search(txt) or _SIMPLE_MOL_FORMULA_RE.search(txt)):
        return "CHEMICAL_TABLE"

    if btype == "caption" and (_CHEM_PROSE_RE.search(txt) or _CHEM_CAPTION_RE.match(txt)):
        return "CHEMICAL_DIAGRAM_CAPTION"

    if _SMILES_TAG_RE.search(txt):
        if _REACTION_ARROW_RE.search(txt):
            return "CHEMICAL_REACTION_SCHEME"
        return "SKELETAL_MOLECULAR_STRUCTURE"

    if _REACTION_ARROW_RE.search(txt) and (
        in_chemistry_context or _SIMPLE_MOL_FORMULA_RE.search(txt) or _STRUCTURAL_FORMULA_RE.search(txt) or _CHEM_COND_RE.search(txt)
    ):
        return "CHEMICAL_REACTION_SCHEME"

    if _ROMAN_COMPOUND_ID_RE.fullmatch(txt) and in_chemistry_context:
        return "COMPOUND_IDENTIFIER"

    if _ISOLATED_ATOM_OR_GROUP_RE.fullmatch(txt) and (btype == "formula" or in_chemistry_context):
        return "SKELETAL_MOLECULAR_STRUCTURE"

    if _STRUCTURAL_FORMULA_RE.search(txt):
        return "STRUCTURAL_FORMULA"

    if _SIMPLE_MOL_FORMULA_RE.search(txt):
        if btype == "formula" and len(txt) <= 40:
            if _CHEM_COND_RE.search(txt):
                return "REAGENT"
            return "MOLECULAR_FORMULA"
        if _CHEM_PROSE_RE.search(txt):
            return "CHEMISTRY_PROSE"
        return "MOLECULAR_FORMULA"

    if _CHEM_PROSE_RE.search(txt):
        return "CHEMISTRY_PROSE"

    if in_chemistry_context and _REACTION_TAG_RE.search(txt) and len(txt) <= 20:
        return "CHEMICAL_EQUATION_LABEL"

    return None


def evaluate_chemical_integrity(
    page_obj: dict[str, Any],
    *,
    embedded_image_count: int = 0,
    raw_ocr_text: str = "",
) -> dict[str, Any]:
    """Detect chemical content regions, fragmented molecular structure diagrams,
    misclassified Roman-numeral / atom-label `[FORMULA]` blocks, and SMILES syntax issues.
    """
    page_id = int(page_obj.get("page") or 0)
    blocks = page_obj.get("blocks") or []
    full_text = "\n".join(b.get("text", "") for b in blocks)

    chem_prose_hits = len(_CHEM_PROSE_RE.findall(full_text))
    in_chem_ctx = chem_prose_hits >= 2 or bool(_SMILES_TAG_RE.search(full_text)) or bool(_FRAGMENTED_FORMULA_GARBLE_RE.search(full_text))

    counts = {
        "chemical_regions_detected": 0,
        "molecular_structures_detected": 0,
        "chemical_formulas_detected": 0,
        "reaction_schemes_detected": 0,
        "fragmented_molecular_structures": 0,
        "misclassified_chemical_labels": 0,
    }
    block_classes: dict[int, str] = {}
    flags: list[dict[str, Any]] = []
    smiles_found: list[dict[str, Any]] = []

    isolated_atom_blocks = []
    roman_formula_blocks = []
    garbled_chem_blocks = []

    for idx, blk in enumerate(blocks):
        btype = (blk.get("type") or "paragraph").lower()
        txt = (blk.get("text") or "").strip()
        if not txt:
            continue

        ccls = classify_chemical_block(blk, in_chemistry_context=in_chem_ctx)
        if ccls:
            block_classes[idx] = ccls
            counts["chemical_regions_detected"] += 1
            if ccls in {"SKELETAL_MOLECULAR_STRUCTURE", "STRUCTURAL_FORMULA"}:
                counts["molecular_structures_detected"] += 1
            elif ccls == "MOLECULAR_FORMULA":
                counts["chemical_formulas_detected"] += 1
            elif ccls == "CHEMICAL_REACTION_SCHEME":
                counts["reaction_schemes_detected"] += 1

        # Validate any SMILES strings present
        for sm_m in _SMILES_TAG_RE.finditer(txt):
            sm_str = sm_m.group(1)
            ok_sm, sm_errs = validate_smiles_syntax(sm_str)
            smiles_found.append({"block_index": idx, "smiles": sm_str, "syntax_valid": ok_sm, "errors": sm_errs})
            if not ok_sm:
                flags.append({
                    "page": page_id,
                    "block_index": idx,
                    "reason": "INVALID_SMILES_SYNTAX",
                    "detail": f"{sm_str[:60]}:{','.join(sm_errs)}",
                })

        # Detect fragmented OCR of skeletal chemical diagrams:
        # 1. Explicit known chemical diagram OCR garble (`H_2O \quad 0`, `NH, \quad NOH`, `NH \quad CH, \quad -H1O`)
        if _FRAGMENTED_FORMULA_GARBLE_RE.search(txt):
            garbled_chem_blocks.append((idx, txt[:80]))

        # 1b. Explicit malformed chemical formula typos (e.g. `HNNO_3`, `H1O`, truncated `indig`)
        if _MALFORMED_CHEM_TYPO_RE.search(txt):
            flags.append({
                "page": page_id,
                "block_index": idx,
                "reason": "MALFORMED_CHEMICAL_FORMULA_TYPO",
                "detail": _MALFORMED_CHEM_TYPO_RE.search(txt).group(0),
            })

        # 2. Isolated single-atom / functional-group `[FORMULA]` blocks (`H`, `OH`, `OH H`, `COOH`)
        if btype == "formula" and _ISOLATED_ATOM_OR_GROUP_RE.fullmatch(txt):
            isolated_atom_blocks.append((idx, txt))

        # 3. Standalone Roman numeral (`I`, `II`, `III`) misclassified as `[FORMULA]` in chemistry context
        if btype == "formula" and _ROMAN_COMPOUND_ID_RE.fullmatch(txt) and in_chem_ctx:
            roman_formula_blocks.append((idx, txt))

        # 4. Bare un-delimited reagent/formula (`HNO_3`, `CO_2`, `NH-CH_2-COOH`) in `[FORMULA]` with fragmented siblings
        if btype == "formula" and in_chem_ctx and re.fullmatch(r"(?:HNO_?3|CO_?2|H_?2O|NH_?3|NaOH|HCl)", txt):
            isolated_atom_blocks.append((idx, txt))

    # Fire FRAGMENTED_MOLECULAR_STRUCTURE when multiple disconnected atom/fragment blocks appear in chemistry context
    # OR explicit diagram garble exists OR chemistry page with embedded raster images has isolated atom formula blocks
    if garbled_chem_blocks or (in_chem_ctx and len(isolated_atom_blocks) >= 2) or (in_chem_ctx and embedded_image_count >= 1 and isolated_atom_blocks):
        counts["fragmented_molecular_structures"] = max(1, len(garbled_chem_blocks) + len(isolated_atom_blocks))
        samples = [t for _, t in (garbled_chem_blocks + isolated_atom_blocks)[:6]]
        flags.append({
            "page": page_id,
            "reason": "FRAGMENTED_MOLECULAR_STRUCTURE",
            "detail": f"fragments={samples}",
        })

    # Fire MISCLASSIFIED_CHEMICAL_LABEL when Roman compound labels (`I`, `III`) are tagged as standalone `[FORMULA]`
    if roman_formula_blocks:
        counts["misclassified_chemical_labels"] = len(roman_formula_blocks)
        for idx, txt in roman_formula_blocks:
            flags.append({
                "page": page_id,
                "block_index": idx,
                "reason": "MISCLASSIFIED_CHEMICAL_LABEL",
                "detail": f"compound_id_as_formula:{txt}",
            })

    # Deduplicate flags
    dedup = []
    seen = set()
    for f in flags:
        k = (f.get("reason"), f.get("block_index"), (f.get("detail") or "")[:60])
        if k not in seen:
            seen.add(k)
            dedup.append(f)

    critical_reasons = {
        "FRAGMENTED_MOLECULAR_STRUCTURE",
        "MISCLASSIFIED_CHEMICAL_LABEL",
        "INVALID_SMILES_SYNTAX",
        "MALFORMED_CHEMICAL_FORMULA_TYPO",
    }
    return {
        "is_chemical_page": in_chem_ctx or counts["chemical_regions_detected"] > 0,
        "block_classes": block_classes,
        "counts": counts,
        "flags": dedup,
        "smiles_found": smiles_found,
        "has_critical_chemical_error": any(f["reason"] in critical_reasons for f in dedup),
    }
