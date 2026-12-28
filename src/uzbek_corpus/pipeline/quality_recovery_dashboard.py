"""Read-only data for the dashboard's Quality Recovery tab (QR-v1).

Reads the recovery checkpoint and cached stats, the production checkpoint (read-only)
and the original artifacts. Never writes anything and never changes production counters.
"""

import json
import os
import sqlite3
import threading
from collections import OrderedDict
from pathlib import Path

QR_ROOT = Path("/home/intern/Uzbek_Corpus_Quality_Recovery")
CKPT = QR_ROOT / "checkpoints" / "recovery.sqlite"
STATS = QR_ROOT / "reports" / "live_stats.json"
PAGE_SHARDS = QR_ROOT / "repaired_outputs"
STATUSES = ("validated", "source_verified", "review", "unverifiable", "unresolved", "excluded_foreign")


class _LRU(OrderedDict):
    def __init__(self, size):
        super().__init__()
        self.size = size
        self.lock = threading.Lock()

    def get_or(self, key, make):
        with self.lock:
            if key in self:
                self.move_to_end(key)
                return self[key]
        val = make()
        with self.lock:
            self[key] = val
            while len(self) > self.size:
                self.popitem(last=False)
        return val


class QualityRecoveryData:
    def __init__(self, prod_db):
        self.prod_db = prod_db
        self._stats = (0.0, {})
        self._images = _LRU(24)
        self._raw = _LRU(4)

    def _conn(self, path):
        c = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
        c.execute("PRAGMA query_only=ON")
        return c

    def stats(self):
        try:
            mt = STATS.stat().st_mtime
        except OSError:
            return {"available": False}
        if mt != self._stats[0]:
            self._stats = (mt, json.loads(STATS.read_text(encoding="utf-8")))
        out = dict(self._stats[1])
        out["available"] = True
        out["stats_age_sec"] = round(max(0.0, __import__("time").time() - mt), 1)
        pid_alive = any("run_quality_recovery" in (Path(f"/proc/{p}/cmdline").read_bytes().decode(errors="ignore"))
                        for p in os.listdir("/proc") if p.isdigit() and _readable(f"/proc/{p}/cmdline"))
        out["worker_running"] = pid_alive
        return out

    def pages(self, status="", limit=25, q=""):
        if not CKPT.exists():
            return {"rows": []}
        limit = max(1, min(int(limit), 100))
        sql = ("SELECT doc_sha, page, pdf, status, method, language, found, repairs, cer_before, cer "
               "FROM pages")
        cond, params = ["scope='active'"], []
        if status in STATUSES:
            cond.append("status=?")
            params.append(status)
        if q:
            cond.append("(pdf LIKE ? OR found LIKE ? OR doc_sha LIKE ?)")
            params += [f"%{q}%", f"%{q}%", f"{q}%"]
        if cond:
            sql += " WHERE " + " AND ".join(cond)
        sql += " ORDER BY processed_at DESC LIMIT ?"
        params.append(limit)
        with self._conn(CKPT) as c:
            rows = c.execute(sql, params).fetchall()
        return {"rows": [{"doc": r[0], "page": r[1], "pdf": Path(r[2] or "").name, "status": r[3], "method": r[4],
                          "language": r[5], "found": json.loads(r[6]), "repairs": json.loads(r[7]),
                          "cer_before": r[8], "cer": r[9]} for r in rows]}

    def page(self, doc, page):
        page = int(page)
        with self._conn(CKPT) as c:
            row = c.execute("SELECT job_id, pdf, shard, offset, length FROM pages WHERE doc_sha=? AND page=?",
                            (doc, page)).fetchone()
        if not row:
            return {"error": "not audited"}
        job_id, pdf, shard, off, ln = row
        with open(PAGE_SHARDS / shard, "rb") as f:
            f.seek(off)
            rec = json.loads(f.read(ln))
        with self._conn(self.prod_db) as p:
            out_path, ocr_path = p.execute("SELECT output_path, ocr_json_path FROM correction_jobs WHERE job_id=?",
                                           (job_id,)).fetchone()
        model = ""
        try:
            res = json.load(open(out_path, encoding="utf-8"))
            po = next((x for x in res["corrected"]["pages"] if x["page"] == page), {})
            model = "\n\n".join(b.get("text", "") for b in po.get("blocks", []))
        except Exception as err:
            model = f"[unavailable: {type(err).__name__}]"
        raw = ""
        try:
            from uzbek_corpus.storage import load_ocr
            raw = (self._raw.get_or(ocr_path, lambda: load_ocr(ocr_path)).get(page) or {}).get("text", "")
        except Exception as err:
            raw = f"[unavailable: {type(err).__name__}]"
        return {"doc": doc, "page": page, "pdf": pdf, "job_id": job_id, "raw_ocr": raw, "model_output": model,
                "repaired": "\n\n".join(b["text"] for b in rec["blocks"]), "status": rec["status"],
                "method": rec["method"], "language": rec["language"], "found": rec["found"],
                "repairs": rec["repairs"], "repair_log": rec["repair_log"], "evidence": rec["evidence"],
                "validation": rec["validation"], "cer_before": rec["cer_before"], "rules": rec["rules"],
                "result_path": out_path}

    def image(self, doc, page):
        page = int(page)

        def render():
            import fitz
            with self._conn(CKPT) as c:
                pdf = c.execute("SELECT pdf FROM pages WHERE doc_sha=? AND page=?", (doc, page)).fetchone()[0]
            d = fitz.open(pdf)
            pg = d[page - 1]
            zoom = min(1.6, 900 / max(pg.rect.width, pg.rect.height))
            return pg.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png")

        return self._images.get_or((doc, page), render)


def _readable(path):
    try:
        return os.access(path, os.R_OK)
    except OSError:
        return False
