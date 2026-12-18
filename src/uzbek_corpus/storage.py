import json
import os
import threading
from collections import OrderedDict
from pathlib import Path

_OCR_CACHE_LOCK = threading.Lock()
_OCR_CACHE = OrderedDict()
_OCR_CACHE_MAX = 64


def atomic_json(path, data, fsync=True):
    """Write JSON atomically via same-directory temp file and os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_name(
        f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )

    try:
        with temporary.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def load_ocr(path):
    """Thread-safe bounded LRU cache returning {page_id: page_dict} from OCR JSON."""
    key = str(path)

    with _OCR_CACHE_LOCK:
        cached = _OCR_CACHE.get(key)
        if cached is not None:
            _OCR_CACHE.move_to_end(key)
            return cached

    data = json.loads(Path(key).read_text(encoding="utf-8"))
    parsed = {p["page"]: p for p in data["pages"]}

    with _OCR_CACHE_LOCK:
        _OCR_CACHE[key] = parsed
        _OCR_CACHE.move_to_end(key)
        while len(_OCR_CACHE) > _OCR_CACHE_MAX:
            _OCR_CACHE.popitem(last=False)

    return parsed
