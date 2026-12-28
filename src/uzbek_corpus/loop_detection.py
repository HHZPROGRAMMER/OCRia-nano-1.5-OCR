"""Source-aware degeneration-loop detection (LOOP-v2).

Replaces the purely pattern-based checks that also fired on faithful copies of the source:
table-of-contents dot leaders ("........ 151"), repeated poetry refrains, table rows and
dictionary headwords. A repetition counts as a model loop only when

  * the repeated unit is not a leader (dots, dashes, underscores) or a table rule within limits, and
  * the source does not contain that unit about as often as the output does.

Whitespace runaway is always a loop: no source page needs 120+ consecutive whitespace
characters, and under strict JSON-schema decoding it appears between JSON tokens.
"""

import re

WS_RUNAWAY_MIN = 120
TOKEN_MIN_REPEATS = 10       # unit of 2-12 letters/digits repeated back to back
PHRASE_MIN_REPEATS = 8       # unit of 12-64 non-space characters
MULTIWORD_MIN_REPEATS = 5    # unit of 12-90 characters including spaces
SOURCE_SUPPORT = 0.8         # source must contain >= 80% as many copies to excuse a repeat

_WS = re.compile(r"(?:[ \t\r\n]|\\n|\\t|\\r){%d,}" % WS_RUNAWAY_MIN)
_TOKEN = re.compile(r"([^\W_]{2,12})\1{%d,}" % (TOKEN_MIN_REPEATS - 1))
_PHRASE = re.compile(r"(\S{12,64}?)\1{%d,}" % (PHRASE_MIN_REPEATS - 1))
_MULTI = re.compile(r"([^\W_][^\"{}\n]{11,89}?)\1{%d,}" % (MULTIWORD_MIN_REPEATS - 1))
_LETTERS = re.compile(r"[^\W\d_]")
# JSON escapes that may sit inside a repeated unit in the raw stream.
_UNESCAPE = (("\\n", "\n"), ("\\t", "\t"), ('\\"', '"'), ("\\\\", "\\"))


def _plain(s):
    for a, b in _UNESCAPE:
        s = s.replace(a, b)
    return s


_LEADER = re.compile(r"^[\s.·…_\-–—]+$")          # TOC dot leaders, fill-in lines
_TABLE_RULE = re.compile(r"^[\s|:\-]+$")            # markdown header separators "|---|---|"
_TABLE_EMPTY = re.compile(r"^[\s|]+$")               # empty table cells / rows
MAX_TABLE_RULE_REPEATS = 64     # one "|---" per column
MAX_EMPTY_CELL_REPEATS = 40     # a blank form may have a few empty rows, not hundreds of cells


def _excused(unit, repeats, source):
    """True when the repetition is a faithful copy of source layout, not a model loop."""
    plain = _plain(unit)
    if _LEADER.match(plain):
        return True
    if _TABLE_RULE.match(plain) and "-" in plain:
        return repeats <= MAX_TABLE_RULE_REPEATS
    if _TABLE_EMPTY.match(plain):
        return repeats <= MAX_EMPTY_CELL_REPEATS
    if source and plain.strip():
        return source.count(plain.strip()) >= SOURCE_SUPPORT * repeats
    return False


def detect_loop(text, source=None):
    """Return a loop reason or None. `source` is the request's input text (optional)."""
    if not text or len(text) < 120:
        return None
    if _WS.search(text):
        return "WHITESPACE_RUNAWAY_LOOP"
    for name, rx in (("TOKEN_REPETITION_LOOP", _TOKEN), ("PHRASE_REPETITION_LOOP", _PHRASE),
                     ("MULTIWORD_PHRASE_LOOP", _MULTI)):
        for m in rx.finditer(text):
            unit = m.group(1)
            repeats = len(m.group(0)) // len(unit)
            if not _excused(unit, repeats, source):
                return name
    return None
