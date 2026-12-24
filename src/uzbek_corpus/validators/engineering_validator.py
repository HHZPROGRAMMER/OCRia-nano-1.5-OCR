"""Engineering & Technical Document Quality Validator.

Handles recurring production corruptions in engineering, diploma, and technical documents:
  1. Technical notation corruption (`tmax =220o S`, `tmin =180o S`, `+- 1o S`, `K=K1*K2*K3`).
  2. Table boundary contamination (ordinary prose paragraphs, equations, or footers trapped inside `[TABLE]` blocks).
  3. Repeated GOST / engineering drawing title-block artifacts (`Oʻzg`, `Varaq`/`Varoq`, `Hujjat`/`Xujjat`, `Imzo`, `Sana`,
     repeated document identifiers like `TI-MЭM-400...`, printed sheet numbers) — removed ONLY when verified as repeated
     across pages, with full provenance preserved.
  4. Numerical consistency validation across tables, equations, and prose (e.g. conflicting `T1`/`T3` values) —
     verifies against original PDF source and NEVER mutates genuine source inconsistencies.
  5. Contextual Uzbek intra-word encoding corruption repair (`maщsulot` -> `mahsulot`, `aщamiyatga` -> `ahamiyatga`,
     `kыrsatishlardan` -> `koʻrsatishlardan`) while preserving technical identifiers (`TI-MЭM-400`, `SNiP 2-32-83`, `MATLAB`)
     and original author spelling.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import pymupdf

from uzbek_corpus.validators.table_validator import extract_table_structure, validate_table

# ---------------------------------------------------------------------------
# 1. Technical notation patterns (indices, temperature units, +/-, formulas)
# ---------------------------------------------------------------------------
_TECH_DEG_CORRUPT_RE = re.compile(
    r"(?<!\$)\b\d+(?:[.,]\d+)?\s*[oоOО]\s*[SCСC]\b"
)
_TECH_PM_ASCII_RE = re.compile(
    r"(?:=\s*|\s)\+-\s*\d+(?:[.,]\d+)?\s*(?:[oо°]\s*[SCС]|%|\b)"
)
_FLATTENED_TECH_INDEX_RE = re.compile(
    r"(?<!\$)(?<!\\)(?:\b(?:tmax|tmin|turt|Amax|Amin|Aurta|Kob)\s*=|\bK\s*=\s*K1\s*\*\s*K2\s*\*\s*K3\b)"
)
_TECH_EQ_ASSIGN_RE = re.compile(
    r"(?<!\\cdot\s)(?<!\\times\s)(?<!\*\s)(?<!\*)(?:(?:\$)?\b([A-Za-z])(?:_\{?([A-Za-z0-9]{1,5})\}?|([0-9]))(?:\$)?)\s*=\s*(-?\d+(?:[.,]\d+)?)"
)

# ---------------------------------------------------------------------------
# 2. GOST / Engineering drawing title-block patterns
# ---------------------------------------------------------------------------
_TITLE_BLOCK_FIELD_RE = re.compile(
    r"\b(?:O['’ʻʼ]?zg|Var[oa]q|[XH]ujjat|Imzo|Sana|Tekshirdi|Tuzdi|Nazorat|Tasdiqladi|Лист|Изм|Докум|Подп|Дата)\b",
    re.IGNORECASE,
)
_TITLE_BLOCK_FOOTER_LINE_RE = re.compile(
    r"(?:O['’ʻʼ]?zg\s+Var[oa]q\s+[XH]ujjat\s+Imzo\s+Sana|"
    r"Var[oa]q\s+[XH]ujjat\s+Imzo\s+Sana|"
    r"Изм\.?\s+Лист\s+№?\s*докум)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# 3. Unambiguous intra-word Cyrillic-in-Latin encoding glitches (old Uzbek Word/translit)
#    Strictly targets lowercase Uzbek Latin words containing Cyrillic `щ` (h) or `ы` (oʻ)
#    while preserving uppercase technical codes like `TI-MЭM-400` and Cyrillic prose.
# ---------------------------------------------------------------------------
_EXPLICIT_UZ_ENCODING_GLITCHES = (
    (re.compile(r"\bmaщsulot([a-zʻʼ']*)\b"), r"mahsulot\1"),
    (re.compile(r"\bMaщsulot([a-zʻʼ']*)\b"), r"Mahsulot\1"),
    (re.compile(r"\baщamiyat([a-zʻʼ']*)\b"), r"ahamiyat\1"),
    (re.compile(r"\bAщamiyat([a-zʻʼ']*)\b"), r"Ahamiyat\1"),
    (re.compile(r"\bkыrsat([a-zʻʼ']*)\b"), r"koʻrsat\1"),
    (re.compile(r"\bKыrsat([a-zʻʼ']*)\b"), r"Koʻrsat\1"),
)
# General intra-word Cyrillic `щ` or `ы` inside a predominantly lowercase Latin token (never uppercase codes like TI-MЭM-400)
_INTRA_LATIN_SHCH_RE = re.compile(r"\b([A-Za-z][a-z]{0,12})щ([a-z]{2,15})\b")
_INTRA_LATIN_YERY_RE = re.compile(r"\b([A-Za-z][a-z]{0,12})ы([a-z]{2,15})\b")
_MATH_SPAN_RE = re.compile(r"(\$\$[\s\S]*?\$\$|\$(?:\\.|[^$\\])+\$)")


def repair_uzbek_technical_encoding_glitches(text: str) -> tuple[str, list[str]]:
    """Deterministically repair unambiguous intra-word Cyrillic-in-Latin encoding glitches
    (`maщsulot` -> `mahsulot`, `aщamiyatga` -> `ahamiyatga`, `kыrsatishlardan` -> `koʻrsatishlardan`)
    outside math spans, while preserving technical identifiers (`TI-MЭM-400`) and author spelling."""
    if not text or ("щ" not in text and "ы" not in text):
        return text, []

    fixes: list[str] = []
    stashed: list[str] = []

    def _stash(m: re.Match) -> str:
        stashed.append(m.group(0))
        return f"\x00ENGMATH{len(stashed) - 1}\x00"

    work = _MATH_SPAN_RE.sub(_stash, text)

    for pat, repl in _EXPLICIT_UZ_ENCODING_GLITCHES:
        def _sub_log(m: re.Match, _r: str = repl) -> str:
            out = m.expand(_r)
            fixes.append(f"{m.group(0)}->{out}")
            return out
        work = pat.sub(_sub_log, work)

    # Secondary check for any remaining lowercase Latin word with embedded Cyrillic `щ` (h)
    def _fix_shch(m: re.Match) -> str:
        out = f"{m.group(1)}h{m.group(2)}"
        fixes.append(f"{m.group(0)}->{out}")
        return out
    work = _INTRA_LATIN_SHCH_RE.sub(_fix_shch, work)

    def _fix_yery(m: re.Match) -> str:
        out = f"{m.group(1)}oʻ{m.group(2)}"
        fixes.append(f"{m.group(0)}->{out}")
        return out
    work = _INTRA_LATIN_YERY_RE.sub(_fix_yery, work)

    for idx, orig in enumerate(stashed):
        work = work.replace(f"\x00ENGMATH{idx}\x00", orig)

    return work, fixes


def detect_table_boundary_contamination(block_text: str) -> list[str]:
    """Detect ordinary prose paragraphs, equations, or title-block footers erroneously
    trapped inside a `[TABLE]` block (e.g. ziyonet_103713.pdf p.62)."""
    if not block_text or not block_text.strip():
        return []
    issues: list[str] = []
    lines = [ln.strip() for ln in block_text.splitlines()]
    pipe_lines = [ln for ln in lines if ln.startswith("|")]
    non_pipe_non_empty = [ln for ln in lines if ln and not ln.startswith("|")]

    # Case 1: Unpiped raw block tagged as `table` that contains multi-sentence narrative prose
    if len(pipe_lines) < 3:
        prose_like = [
            ln for ln in non_pipe_non_empty
            if len(ln) >= 55 and re.search(r"[a-z\u0430-\u044f]{4,}\s+[a-z\u0430-\u044f]{3,}", ln) and ln.endswith((".", ":", ";", ","))
        ]
        if len(prose_like) >= 2:
            issues.append("TABLE_PROSE_CONTAMINATION_UNPIPED")
        if _TITLE_BLOCK_FOOTER_LINE_RE.search(block_text):
            issues.append("TABLE_CONTAINS_TITLE_BLOCK_ARTIFACT")
        return issues

    # Case 2: Valid Markdown table followed/mixed with trailing prose paragraphs inside the same block
    trailing_prose = [
        ln for ln in non_pipe_non_empty
        if len(ln) >= 50 and re.search(r"[a-z\u0430-\u044f]{4,}\s+[a-z\u0430-\u044f]{3,}", ln)
    ]
    if trailing_prose:
        issues.append("TABLE_PROSE_CONTAMINATION_TRAILING")
    if _TITLE_BLOCK_FOOTER_LINE_RE.search(block_text):
        issues.append("TABLE_CONTAINS_TITLE_BLOCK_ARTIFACT")
    return issues


def detect_engineering_title_block_in_text(text: str) -> bool:
    """Return True if a text block contains a GOST / Uzbek engineering title-block stamp."""
    if not text:
        return False
    if _TITLE_BLOCK_FOOTER_LINE_RE.search(text):
        return True
    fields = {m.group(0).casefold() for m in _TITLE_BLOCK_FIELD_RE.finditer(text)}
    return len(fields) >= 4


def verify_repeated_engineering_title_block(
    pdf_path: str,
    physical_page_id: int,
    *,
    bottom_fraction: float = 0.84,
) -> dict[str, Any]:
    """Verify whether the bottom frame (`y0 >= bottom_fraction * page_height`) of a PDF page
    is a repeated GOST / engineering title-block artifact across neighboring pages.

    NEVER authorizes removal unless confirmed repeated on >= 2 pages in the document!
    """
    result: dict[str, Any] = {
        "has_title_block": False,
        "verified_repeated": False,
        "y_cutoff": None,
        "bbox": None,
        "title_block_text": "",
        "sheet_number": None,
        "confirmed_on_pages": [],
        "matched_fields": [],
    }
    if not pdf_path or not Path(pdf_path).is_file():
        return result

    def _extract_bottom_stamp(pg: Any) -> tuple[str, list[float] | None, list[str], str | None]:
        h = float(pg.rect.height)
        y_thr = h * bottom_fraction
        d = pg.get_text("dict")
        texts: list[str] = []
        x0s, y0s, x1s, y1s = [], [], [], []
        sheet_num = None
        for blk in d.get("blocks", []):
            if blk.get("type") != 0:
                continue
            bx0, by0, bx1, by1 = [float(v) for v in blk["bbox"]]
            if by0 < y_thr:
                continue
            btxt = " ".join(
                "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
                for ln in blk.get("lines", [])
            ).strip()
            if not btxt:
                continue
            texts.append(btxt)
            x0s.append(bx0)
            y0s.append(by0)
            x1s.append(bx1)
            y1s.append(by1)
            if re.fullmatch(r"\d{1,4}", btxt):
                sheet_num = btxt
        joined = " | ".join(texts)
        fields = sorted({m.group(0).casefold() for m in _TITLE_BLOCK_FIELD_RE.finditer(joined)})
        bbox = [round(min(x0s), 2), round(min(y0s), 2), round(max(x1s), 2), round(max(y1s), 2)] if x0s else None
        return joined, bbox, fields, sheet_num

    doc = pymupdf.open(str(pdf_path))
    try:
        n_pages = len(doc)
        if physical_page_id < 1 or physical_page_id > n_pages:
            return result
        cur_pg = doc.load_page(physical_page_id - 1)
        cur_txt, cur_bbox, cur_fields, cur_sheet = _extract_bottom_stamp(cur_pg)
        if len(cur_fields) < 3 or not cur_bbox:
            return result

        result["has_title_block"] = True
        result["bbox"] = cur_bbox
        result["y_cutoff"] = round(cur_bbox[1] - 4.0, 2)
        result["title_block_text"] = cur_txt
        result["sheet_number"] = cur_sheet
        result["matched_fields"] = cur_fields

        # Check adjacent pages to confirm this is genuinely a repeated document title block
        confirmed = [physical_page_id]
        cur_tokens = {w.casefold() for w in re.findall(r"[A-Za-z\u0400-\u052F0-9-]{4,}", cur_txt)}
        for delta in (-1, 1, -2, 2):
            np = physical_page_id + delta
            if 1 <= np <= n_pages:
                ntxt, _, nfields, _ = _extract_bottom_stamp(doc.load_page(np - 1))
                if len(nfields) >= 3:
                    ntoks = {w.casefold() for w in re.findall(r"[A-Za-z\u0400-\u052F0-9-]{4,}", ntxt)}
                    overlap = len(cur_tokens & ntoks) / max(1, len(cur_tokens))
                    if overlap >= 0.65:
                        confirmed.append(np)

        result["confirmed_on_pages"] = sorted(set(confirmed))
        result["verified_repeated"] = len(result["confirmed_on_pages"]) >= 2
    finally:
        doc.close()
    return result


def _canonical_var_name(raw_header_or_var: str) -> str | None:
    """Normalize a technical variable header/token like `Dinamik kursatkichlar: $T_1$` or `K_{ob}` -> `T1`, `Kob`."""
    if not raw_header_or_var:
        return None
    # Take the leaf part after `:` or `/` for hierarchical Markdown headers
    leaf = re.split(r"[:/]", raw_header_or_var)[-1].strip()
    # Strip LaTeX wrappers `$`, `\text{...}`, `\mathrm{...}`, braces, whitespace
    leaf = leaf.replace("$", "")
    leaf = re.sub(r"\\(?:text|mathrm|mathbf)\{([^}]*)\}", r"\1", leaf)
    leaf = re.sub(r"[{}_\s]", "", leaf)
    # Match engineering parameter symbols: K1, K2, K3, Kob, T1, T2, T3, Amax, Amin, Aurta, dA, Z
    if re.fullmatch(r"(?:[KTAPRVt]\d{1,2}|[KTAPt](?:max|min|ob|urt|urta)|d[A-Za-z]|[ZK])", leaf):
        return leaf
    return None


def _norm_num_str(val: str) -> str:
    s = (val or "").strip().replace(",", ".")
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
        return f"{f:g}"
    except ValueError:
        return s


def extract_parameter_assignments(page_obj: dict[str, Any]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Extract parameter -> values from (1) Markdown tables and (2) prose/equation blocks."""
    table_vals: dict[str, list[str]] = {}
    text_vals: dict[str, list[str]] = {}

    for blk in page_obj.get("blocks") or []:
        btype = (blk.get("type") or "paragraph").lower()
        txt = blk.get("text") or ""
        if btype == "table":
            struct = extract_table_structure(txt)
            if struct:
                headers = struct["headers"]
                for row in struct["rows"]:
                    for hdr, cell in zip(headers, row):
                        var = _canonical_var_name(hdr)
                        c_clean = cell.strip().replace("$", "")
                        if var and re.fullmatch(r"-?\d+(?:[.,]\d+)?", c_clean):
                            nv = _norm_num_str(c_clean)
                            if nv not in table_vals.setdefault(var, []):
                                table_vals[var].append(nv)
        else:
            # Strip \text{} inside math so `$T_{1} = 30$` and `$K_{\text{ob}} = 1.11$` both parse cleanly
            clean = re.sub(r"\\(?:text|mathrm)\{([^}]*)\}", r"\1", txt)
            for m in _TECH_EQ_ASSIGN_RE.finditer(clean):
                base = m.group(1)
                sub = m.group(2) or m.group(3) or ""
                var = _canonical_var_name(f"{base}{sub}")
                nv = _norm_num_str(m.group(4))
                if var:
                    if nv not in text_vals.setdefault(var, []):
                        text_vals[var].append(nv)

    return table_vals, text_vals


def check_numerical_consistency(
    page_obj: dict[str, Any],
    *,
    native_table_vals: dict[str, list[str]] | None = None,
    native_text_vals: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Compare parameter values across tables vs equations/prose.
    If a conflict exists, checks whether the original PDF itself contains that exact conflict:
      - If confirmed in source PDF -> marks `source_confirmed_inconsistency=True` and preserves BOTH original values.
      - If NOT confirmed in source PDF -> marks `unconfirmed_conflicts` so recovery/review catches OCR/LLM swaps.
    """
    table_vals, text_vals = extract_parameter_assignments(page_obj)
    shared = sorted(set(table_vals) & set(text_vals))
    consistent: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []

    for var in shared:
        tv = table_vals[var]
        pv = text_vals[var]
        if set(tv) == set(pv):
            consistent.append({"variable": var, "value": tv[0]})
        else:
            src_confirmed = False
            if native_table_vals is not None and native_text_vals is not None:
                ntv = native_table_vals.get(var, [])
                npv = native_text_vals.get(var, [])
                if set(ntv) == set(tv) and set(npv) == set(pv) and set(ntv) != set(npv):
                    src_confirmed = True
            conflicts.append({
                "variable": var,
                "table_values": tv,
                "text_values": pv,
                "source_confirmed_inconsistency": src_confirmed,
            })

    return {
        "table_parameters": table_vals,
        "text_parameters": text_vals,
        "consistent": consistent,
        "conflicts": conflicts,
        "has_unconfirmed_conflict": any(not c["source_confirmed_inconsistency"] for c in conflicts),
        "has_source_confirmed_conflict": any(c["source_confirmed_inconsistency"] for c in conflicts),
    }


def evaluate_engineering_integrity(
    page_obj: dict[str, Any],
    *,
    pdf_path: str = "",
    physical_page_id: int | None = None,
    native_table_vals: dict[str, list[str]] | None = None,
    native_text_vals: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Unified technical & engineering document audit for a single page."""
    page_id = int(page_obj.get("page") or 0)
    blocks = page_obj.get("blocks") or []
    flags: list[dict[str, Any]] = []

    counts = {
        "technical_notation_errors": 0,
        "table_boundary_errors": 0,
        "title_block_artifacts": 0,
        "numerical_conflicts": 0,
        "source_confirmed_conflicts": 0,
        "uzbek_encoding_glitches": 0,
    }

    for idx, blk in enumerate(blocks):
        btype = (blk.get("type") or "paragraph").lower()
        txt = blk.get("text") or ""
        if not txt.strip():
            continue

        # 1. Table boundary contamination
        if btype == "table":
            t_contam = detect_table_boundary_contamination(txt)
            for tc in t_contam:
                counts["table_boundary_errors"] += 1
                flags.append({
                    "page": page_id,
                    "block_index": idx,
                    "reason": tc,
                    "detail": txt[:140],
                })
            # Also flag unpiped table without valid Markdown structure
            if validate_table(txt) and "TABLE_PROSE_CONTAMINATION_UNPIPED" not in t_contam:
                counts["table_boundary_errors"] += 1
                flags.append({
                    "page": page_id,
                    "block_index": idx,
                    "reason": "MALFORMED_ENGINEERING_TABLE",
                    "detail": "; ".join(validate_table(txt)[:2]),
                })

        # 2. Technical notation corruption (temperature `220o S`, `+- 1o S`, flattened `tmax =`, `K=K1*K2*K3`)
        if _TECH_DEG_CORRUPT_RE.search(txt):
            counts["technical_notation_errors"] += 1
            flags.append({
                "page": page_id,
                "block_index": idx,
                "reason": "TECHNICAL_TEMPERATURE_NOTATION_CORRUPTION",
                "detail": _TECH_DEG_CORRUPT_RE.search(txt).group(0),
            })
        if _TECH_PM_ASCII_RE.search(txt):
            counts["technical_notation_errors"] += 1
            flags.append({
                "page": page_id,
                "block_index": idx,
                "reason": "TECHNICAL_PM_NOTATION_CORRUPTION",
                "detail": _TECH_PM_ASCII_RE.search(txt).group(0).strip(),
            })
        if _FLATTENED_TECH_INDEX_RE.search(txt):
            counts["technical_notation_errors"] += 1
            flags.append({
                "page": page_id,
                "block_index": idx,
                "reason": "TECHNICAL_INDEX_FLATTENED",
                "detail": _FLATTENED_TECH_INDEX_RE.search(txt).group(0),
            })

        # 3. Engineering title-block artifact left in body text
        if detect_engineering_title_block_in_text(txt):
            counts["title_block_artifacts"] += 1
            flags.append({
                "page": page_id,
                "block_index": idx,
                "reason": "ENGINEERING_TITLE_BLOCK_ARTIFACT",
                "detail": txt[-140:],
            })

        # 4. Uzbek intra-word Cyrillic-in-Latin encoding glitches (`maщsulot`, `kыrsatishlardan`)
        _, ufixes = repair_uzbek_technical_encoding_glitches(txt)
        if ufixes:
            counts["uzbek_encoding_glitches"] += len(ufixes)
            flags.append({
                "page": page_id,
                "block_index": idx,
                "reason": "UZBEK_INTRA_WORD_ENCODING_GLITCH",
                "detail": ", ".join(ufixes[:5]),
            })

    # 5. Cross-block numerical consistency (Table vs Prose/Equations)
    num_chk = check_numerical_consistency(
        page_obj,
        native_table_vals=native_table_vals,
        native_text_vals=native_text_vals,
    )
    for conf in num_chk["conflicts"]:
        if conf["source_confirmed_inconsistency"]:
            counts["source_confirmed_conflicts"] += 1
        else:
            counts["numerical_conflicts"] += 1
            flags.append({
                "page": page_id,
                "reason": "NUMERICAL_CONSISTENCY_CONFLICT",
                "detail": f"{conf['variable']}: table={conf['table_values']} vs text={conf['text_values']}",
            })

    critical_reasons = {
        "TABLE_PROSE_CONTAMINATION_UNPIPED",
        "TABLE_PROSE_CONTAMINATION_TRAILING",
        "TABLE_CONTAINS_TITLE_BLOCK_ARTIFACT",
        "MALFORMED_ENGINEERING_TABLE",
        "TECHNICAL_TEMPERATURE_NOTATION_CORRUPTION",
        "TECHNICAL_PM_NOTATION_CORRUPTION",
        "TECHNICAL_INDEX_FLATTENED",
        "ENGINEERING_TITLE_BLOCK_ARTIFACT",
        "UZBEK_INTRA_WORD_ENCODING_GLITCH",
        "NUMERICAL_CONSISTENCY_CONFLICT",
    }

    return {
        "is_engineering_page": any(counts.values()) or bool(num_chk["consistent"] or num_chk["conflicts"]),
        "counts": counts,
        "flags": flags,
        "numerical_consistency": num_chk,
        "has_critical_engineering_error": any(f["reason"] in critical_reasons for f in flags),
    }
