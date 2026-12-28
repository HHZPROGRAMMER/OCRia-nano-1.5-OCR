"""Read-only telemetry for the Dataset Assembly dashboard tab (ASM-v1).

Sources: assembly_checkpoint.sqlite (read-only, WAL-aware), assembly_status.json, the assembly log
tail, statistics.json / manifest.json / SHA256SUMS once written, and /proc for the live process.
Cheap queries refresh every few seconds; the quality-reason scan of staged records runs in a
background thread and is cached. Nothing here writes to the assembly outputs.
"""
import json
import os
import sqlite3
import threading
import time
from collections import Counter, deque
from pathlib import Path

OUT = Path("/home/intern/Uzbek_Corpus_Quality_Recovery/final_dataset/active_1_1m_section_assembly")
LOG = Path("/home/intern/Uzbek_Corpus_Quality_Recovery/reports/section_assembly.log")
CK = OUT / "assembly_checkpoint.sqlite"
STAGE = OUT / "staging"
FINAL_FILES = ["uzbek_active_sections.jsonl", "review_required_sections.jsonl", "held_sections.jsonl",
               "quarantine_sections.jsonl", "excluded_sections.jsonl", "cross_boundary_sections.jsonl",
               "uzbek_active_part_01.jsonl", "uzbek_active_part_02.jsonl", "uzbek_active_part_03.jsonl",
               "uzbek_active_part_04.jsonl", "section_provenance.jsonl", "page_coverage_manifest.jsonl"]
QUALITY_MAP = {
    "dropped_source_words": {"CONTENT_OMISSION"},
    "unsupported_model_additions": {"UNSUPPORTED_ADDITION"},
    "encoding_corruption": {"RESIDUAL_CORRUPTION", "critical_text_pattern", "legacy_font_residue", "internal_label_leak"},
    "repetition_loops": {"REPETITION_LOOP", "REPEATED_PARAGRAPH"},
    "script_changed": {"SCRIPT_CHANGED"},
}


def _tail(path, nbytes=60000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            return [l for l in f.read().decode("utf-8", "replace").splitlines() if l.startswith("[asm")]
    except OSError:
        return []


def _proc(script="run_section_assembly.py"):
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        if any(script.encode() in c for c in cmd) and b"bash" not in cmd[0]:
            try:
                ppid = int(open(f"/proc/{pid}/stat").read().split(")")[1].split()[1])
                pcmd = open(f"/proc/{ppid}/cmdline", "rb").read()
            except OSError:
                pcmd = b""
            if script.encode() in pcmd:
                continue  # a pool worker; report the parent
            st = os.stat(f"/proc/{pid}")
            return {"pid": int(pid), "args": [c.decode() for c in cmd if c][2:], "started": st.st_ctime}
    return None


class AssemblyData:
    def __init__(self, kind="qr"):
        self.kind = kind
        if kind == "raw":
            self.out = OUT.parent / "active_phase_raw_assembly_ASM-RAW-v1"
            self.log, self.script = LOG.parent / "raw_assembly.log", "run_raw_assembly.py"
            self.final_files = ["uzbek_corpus_active_phase_raw_assembled.jsonl", "section_provenance.jsonl",
                                "pdf_manifest.jsonl", "coverage_report.json", "dataset_statistics.json"]
            self.stats_file = "dataset_statistics.json"
        else:
            self.out, self.log, self.script, self.final_files = OUT, LOG, "run_section_assembly.py", FINAL_FILES
            self.stats_file = "statistics.json"
        self.ck, self.stage = self.out / "assembly_checkpoint.sqlite", self.out / "staging"
        self.lock = threading.Lock()
        self.cache, self.cache_t = None, 0
        self.series = deque(maxlen=720)  # ~1 h at 5 s
        self.quality, self.quality_t, self.quality_busy = None, 0, False

    def _conn(self):
        return sqlite3.connect(f"file:{self.ck}?mode=ro", uri=True, timeout=5)

    # ------------------------------------------------------------------ stats
    def stats(self):
        with self.lock:
            if self.cache and time.time() - self.cache_t < 3:
                return self.cache
        if not self.ck.exists():
            return {"available": False}
        c = self._conn()
        q = lambda sql, *a: c.execute(sql, a).fetchall()
        meta = dict(q("SELECT key, value FROM meta"))
        inv = json.loads(meta.get("inventory", "{}"))
        repairs = json.loads(meta.get("assembly_stats", "{}"))
        docs = dict(q("SELECT phase, COUNT(*) FROM docs GROUP BY phase"))
        tiers = Counter()
        for phase, tier, n in q("SELECT phase, tier, COUNT(*) FROM sections GROUP BY phase, tier"):
            tiers[f"{phase}:{tier}"] = n
        final = dict(q("SELECT final_tier, COUNT(*) FROM sections WHERE final_tier IS NOT NULL GROUP BY final_tier"))
        dup = q("SELECT COUNT(*) FROM sections WHERE final_reason LIKE 'duplicate%'")[0][0]
        tok = q("SELECT SUM(tokens), COUNT(tokens) FROM sections")[0]
        kinds = dict(q("SELECT kind, COUNT(*) FROM pagemap GROUP BY kind"))
        pages_done = sum(kinds.values())
        sec_total = q("SELECT COUNT(*) FROM sections")[0][0]
        c.close()
        status = {}
        try:
            status = json.loads((self.out / "assembly_status.json").read_text())
        except (OSError, ValueError):
            pass
        lines = _tail(self.log)
        proc = _proc(self.script)
        stage = self._stages(lines, docs, status, proc)
        files = {f: (self.out / f).stat().st_size for f in self.final_files if (self.out / f).exists()}
        stage_bytes = sum(p.stat().st_size for p in self.stage.glob("*.jsonl")) if self.stage.exists() else 0
        statistics = None
        if (self.out / self.stats_file).exists():
            try:
                statistics = json.loads((self.out / self.stats_file).read_text())
            except ValueError:
                statistics = None
        rows_written = None
        if statistics:
            rows_written = statistics.get("rows") or sum(v.get("sections", 0) for v in statistics.get("tiers", {}).values())
        elif self.kind == "raw":  # live during export: rows already tokenized and written
            rows_written = tok[1] or None
        now = time.time()
        point = {"t": now, "pages": pages_done, "docs": docs.get("active", 0) + docs.get("cross", 0),
                 "sections": sec_total, "rows": rows_written or 0, "tokens": tok[0] or 0,
                 "bytes": stage_bytes + sum(files.values())}
        with self.lock:
            if not self.series or now - self.series[-1]["t"] >= 4:
                self.series.append(point)
            series = list(self.series)
        rate = self._rates(series)
        target_docs = status.get("documents_assembled", 0) + status.get("documents_remaining", 0)
        res = {
            "available": True, "kind": self.kind, "out_dir": str(self.out), "process": proc, "running": bool(proc), "stages": stage,
            "inventory": inv, "repairs": repairs,
            "target_pages": inv.get("active_pages", inv.get("target_pages")),
            "corrected_pages": inv.get("corrected_pages", inv.get("pages_with_correction_output")),
            "missing_outputs": (inv.get("failed_pages", inv.get("pages_failed_correction", 0))
                                + inv.get("closed_without_output", inv.get("pages_closed_without_output", 0))) if inv else None,
            "pages_processed": pages_done, "page_kinds": kinds,
            "target_docs": target_docs or None, "docs_assembled": docs.get("active", 0),
            "cross_docs_done": docs.get("cross", 0), "cross_docs_total": stage.get("_cross_total"),
            "sections_generated": tiers, "sections_total": sec_total, "final_tiers": final or None,
            "duplicates": dup if final else None, "tokens_counted": tok[0], "token_sections": tok[1],
            "rows_written": rows_written, "files": files, "staging_bytes": stage_bytes,
            "statistics": statistics, "manifest_present": (self.out / "manifest.json").exists(),
            "checksums_present": (self.out / "SHA256SUMS").exists(), "rates": rate, "log_tail": lines[-8:],
            "assembly_status": status, "updated": now,
            "training_ready": False, "kind": self.kind,
            "checksums_present": (self.out / "SHA256SUMS").exists(),
            "approval": ("RAW ASSEMBLED DATASET - original ZehnMind outputs, no filtering or repair - NOT training-ready"
                         if self.kind == "raw" else "AUTOMATIC EXPORT ONLY - not human-approved, not training-ready"),
        }
        with self.lock:
            self.cache, self.cache_t = res, now
        return res

    def _rates(self, s):
        if len(s) < 2:
            return {}
        a, b = s[max(0, len(s) - 13)], s[-1]  # about the last minute
        dt = b["t"] - a["t"]
        if dt <= 0:
            return {}
        return {"pages_per_sec": (b["pages"] - a["pages"]) / dt, "docs_per_min": (b["docs"] - a["docs"]) / dt * 60,
                "sections_per_sec": (b["sections"] - a["sections"]) / dt, "rows_per_min": (b["rows"] - a["rows"]) / dt * 60,
                "tokens_per_sec": (b["tokens"] - a["tokens"]) / dt, "bytes_per_sec": (b["bytes"] - a["bytes"]) / dt}

    def _stages(self, lines, docs, status, proc):
        text = "\n".join(lines)
        if self.kind == "raw":
            return self._raw_stages(text, docs, status, proc)
        args = proc["args"] if proc else []
        st = {}
        asm_done = "assembly done" in text or status.get("documents_remaining") == 0 and docs.get("active")
        st["Document assembly"] = "completed" if asm_done else ("running" if proc and "--assemble" in args else "pending")
        for k in ("Paragraph reconstruction", "Cross-page word reconstruction", "Cross-page sentence reconstruction",
                  "Logical section reconstruction", "Language filtering", "Quality validation (automatic tiers)"):
            st[k] = st["Document assembly"]
        cross_total = None
        for l in lines:
            if "cross-boundary tasks" in l:
                try:
                    cross_total = int(l.split("cross-boundary tasks")[1].split(";")[0])
                except ValueError:
                    pass
        finalize_started = "milestone exported rows hashed" in text
        if finalize_started or (cross_total is not None and docs.get("cross", 0) >= cross_total):
            st["Cross-boundary reconciliation"] = "completed"
        elif "cross-boundary" in text and proc:
            st["Cross-boundary reconciliation"] = "running"
        else:
            st["Cross-boundary reconciliation"] = "pending"
        done = '"integrity_errors"' in text or (self.out / "SHA256SUMS").exists()
        st["Exact duplicate detection"] = "completed" if "tokenizing" in text or done else ("running" if finalize_started else "pending")
        st["Near-duplicate detection"] = "not implemented (exact duplicates only)"
        st["Gemma token counting"] = "completed" if done or "page coverage" in text else (
            "running" if "tokeniz" in text else "pending")
        st["JSONL export"] = "completed" if done else ("running" if "tokenized" in text and proc else "pending")
        st["Final checksum verification"] = "completed" if done else "pending"
        st["Human review / training-ready approval"] = "awaiting review" if done else "pending"
        if not proc and not done:
            for k, v in st.items():
                if v == "running":
                    st[k] = "failed"
        st["_cross_total"] = cross_total
        return st

    def _raw_stages(self, text, docs, status, proc):
        done = '"integrity_errors"' in text and (self.out / "SHA256SUMS").exists()
        asm = "completed" if "assembly done" in text else ("running" if proc else "pending")
        st = {"Inventory and model-identity verification": "completed" if "inventory" in text else ("running" if proc else "pending"),
              "Document assembly (original outputs)": asm}
        for k in ("Paragraph reconstruction", "Cross-page word reconstruction", "Cross-page sentence reconstruction",
                  "Logical section reconstruction"):
            st[k] = asm
        for k in ("Cross-boundary reconciliation", "Language filtering", "Exact and near-duplicate detection",
                  "Quality validation"):
            st[k] = "not applied (raw build)"
        tok = "completed" if "JSONL export written" in text or done else ("running" if "tokeniz" in text and proc else "pending")
        st["Gemma token counting"] = tok
        st["JSONL export"] = tok
        st["Final checksum verification"] = "completed" if done else "pending"
        st["Inspection, filtering and repair (separate step)"] = "awaiting review" if done else "pending"
        if not proc and not done:
            st = {k: ("failed" if v == "running" else v) for k, v in st.items()}
        st["_cross_total"] = None
        return st

    def history(self):
        with self.lock:
            s = list(self.series)
        out = []
        for i in range(1, len(s)):
            a, b = s[i - 1], s[i]
            dt = b["t"] - a["t"] or 1
            out.append({"t": b["t"], "pages_per_sec": (b["pages"] - a["pages"]) / dt,
                        "docs_per_min": (b["docs"] - a["docs"]) / dt * 60,
                        "sections_per_sec": (b["sections"] - a["sections"]) / dt,
                        "rows_per_min": (b["rows"] - a["rows"]) / dt * 60,
                        "tokens_per_sec": (b["tokens"] - a["tokens"]) / dt, "bytes": b["bytes"]})
        return {"points": out}

    # ------------------------------------------------------------------ sections viewer
    def _read(self, fn, off, ln):
        with open(self.stage / fn, "rb") as f:
            f.seek(off)
            return json.loads(f.read(ln))

    def _view(self, r, tokens, final_tier, final_reason):
        text = r.get("text", "")
        return {k: r.get(k) for k in ("section_id", "document_sha256", "pdf_path", "source", "chapter", "section",
                                      "subsection", "heading", "page_start", "page_end", "page_ids", "language",
                                      "tier", "tier_reasons", "unresolved_flags", "gap_flags", "phases",
                                      "block_types", "frozen_pages", "milestone_rows", "duplicates_milestone_export",
                                      "reconciled_tier")} | {
            "text": text, "chars": len(text), "paragraphs": text.count("\n\n") + 1 if text else 0,
            "gemma_tokens": tokens, "final_tier": final_tier, "final_reason": final_reason,
            "multi_page": len(r.get("page_ids") or []) > 1} | ({
            "raw": True, "tier": "complete" if r["complete"] else "incomplete", "tier_reasons": r.get("incomplete_reasons"),
            "cross_page_joins": r.get("cross_page_joins"), "page_jobs": r.get("page_jobs"),
            "language": r.get("language_info")} if "complete" in r else {})

    def latest(self, limit=10, tier=""):
        limit = max(1, min(int(limit), 50))
        c = self._conn()
        sql = "SELECT file, offset, length, tokens, final_tier, final_reason FROM sections"
        args = ()
        if tier:
            sql += " WHERE tier=?"
            args = (tier,)
        rows = c.execute(sql + " ORDER BY rowid DESC LIMIT ?", args + (limit,)).fetchall()
        c.close()
        return {"items": [self._view(self._read(fn, off, ln), t, ft, fr) for fn, off, ln, t, ft, fr in rows]}

    def section(self, sid):
        c = self._conn()
        r = c.execute("SELECT file, offset, length, tokens, final_tier, final_reason FROM sections WHERE section_id=?",
                      (sid,)).fetchone()
        c.close()
        return self._view(self._read(*r[:3]), *r[3:]) if r else {"error": "not found"}

    # ------------------------------------------------------------------ quality scan (background, cached)
    def quality_stats(self):
        if (self.quality is None or time.time() - self.quality_t > 600) and not self.quality_busy:
            self.quality_busy = True
            threading.Thread(target=self._scan_quality, daemon=True).start()
        return self.quality or {"available": False, "note": "First scan of staged records in progress"}

    def _scan_quality(self):
        try:
            c = self._conn()
            counts, examples = Counter(), {}
            handles = {}
            rows = c.execute("SELECT section_id, tier, file, offset, length FROM sections "
                             "WHERE tier IN ('quarantine','held','excluded','cross_boundary','incomplete')").fetchall()
            for sid, tier, fn, off, ln in rows:
                f = handles.get(fn) or handles.setdefault(fn, open(self.stage / fn, "rb"))
                f.seek(off)
                r = json.loads(f.read(ln))
                reasons = set(r.get("tier_reasons") or [])
                cats = [k for k, v in QUALITY_MAP.items() if reasons & v and tier == "quarantine"]
                if tier in ("held", "incomplete") or any(":missing:" in x or ":absent:" in x for x in reasons):
                    cats.append("incomplete_sections")
                if tier == "excluded" and any(x.startswith("foreign:") for x in reasons):
                    cats.append("foreign_language")
                if tier == "cross_boundary" and r.get("phases") == ["frozen", "active"] and (
                        r.get("duplicates_milestone_export") or r.get("reconciled_tier") not in ("accepted", None)):
                    cats.append("cross_boundary_conflicts")
                for k in cats:
                    counts[k] += 1
                    examples.setdefault(k, [])
                    if len(examples[k]) < 5:
                        examples[k].append({"section_id": sid, "pdf": (r.get("pdf_path") or "").split("/")[-1],
                                            "pages": [r.get("page_start"), r.get("page_end")], "reasons": sorted(reasons)[:6]})
            miss = c.execute("SELECT COUNT(*) FROM pagemap WHERE kind IN ('missing','absent') OR kind LIKE 'missing:%'"
                             ).fetchone()[0]
            c.close()
            for f in handles.values():
                f.close()
            counts["missing_source_pages"] = miss
            self.quality = {"available": True, "counts": dict(counts), "examples": examples,
                            "not_detected": ["incorrect_reading_order", "broken_tables_and_formulas"],
                            "scanned_sections": len(rows), "scanned_at": time.time()}
            self.quality_t = time.time()
        except Exception as err:
            self.quality = {"available": False, "note": f"scan failed: {type(err).__name__}: {err}"}
        finally:
            self.quality_busy = False
