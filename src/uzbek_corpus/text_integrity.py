"""Loss-aware character integrity checks shared by the correction worker and its client.

Nothing here deletes characters silently. Model output with an unpaired UTF-16 surrogate
is rejected (the raw response is kept and the request is retried or split), because the
intended character cannot be known. Model *input* never changes on disk; the in-memory
request copy replaces characters that cannot be encoded with U+FFFD and records every
replacement, so the page can be routed to source recovery.
"""

import re
import unicodedata

_LONE_SURROGATE = re.compile(r"[\ud800-\udfff]")
# C0/C1 controls except tab, newline and carriage return; NUL included.
_BAD_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def find_lone_surrogates(obj, path="$"):
    """Yield (json_path, offset, codepoint, context) for unpaired surrogates in any string."""
    if isinstance(obj, str):
        for m in _LONE_SURROGATE.finditer(obj):
            i = m.start()
            ctx = obj[max(0, i - 40):i + 20].encode("utf-8", "backslashreplace").decode("ascii", "replace")
            yield path, i, f"U+{ord(m.group()):04X}", ctx
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from find_lone_surrogates(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for n, v in enumerate(obj):
            yield from find_lone_surrogates(v, f"{path}[{n}]")


def sanitize_input_text(text):
    """Return (request_text, transformations) for one input page; the source is untouched.

    Unpaired surrogates and control characters cannot be sent faithfully, so they become
    U+FFFD and are listed with their offsets. Text is not otherwise normalized here.
    """
    if not text:
        return text, []
    changes = []

    def repl(kind):
        def f(m):
            changes.append({"offset": m.start(), "kind": kind, "codepoint": f"U+{ord(m.group()):04X}"})
            return "\ufffd"
        return f

    out = _LONE_SURROGATE.sub(repl("UNPAIRED_SURROGATE"), text)
    out = _BAD_CONTROL.sub(repl("CONTROL_CHARACTER"), out)
    return out, changes


def output_unicode_problems(obj):
    """Problems that must reject a model response (not silently repaired)."""
    found = list(find_lone_surrogates(obj))
    return [{"path": p, "offset": o, "codepoint": c, "context": ctx} for p, o, c, ctx in found]


def is_nfc(text):
    return unicodedata.is_normalized("NFC", text)
