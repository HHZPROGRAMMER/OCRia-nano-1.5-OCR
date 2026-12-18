import sqlite3
from pathlib import Path

ROOT = Path("/mnt/external_ssd/OCR_llama_index")

DB = ROOT / "checkpoints/qwen_production_v7_4pages.sqlite"

DB.parent.mkdir(parents=True, exist_ok=True)

def main():
    with sqlite3.connect(DB) as conn:

        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA foreign_keys=ON")

        conn.executescript("""
        CREATE TABLE IF NOT EXISTS correction_jobs (
            job_id TEXT PRIMARY KEY,
            document_sha256 TEXT NOT NULL,
            source TEXT NOT NULL,
            pdf_path TEXT NOT NULL,
            ocr_json_path TEXT NOT NULL,
            page_ids TEXT NOT NULL,
            page_count INTEGER NOT NULL,

            status TEXT NOT NULL DEFAULT 'pending'
                CHECK(status IN (
                    'pending',
                    'running',
                    'processed',
                    'needs_recovery',
                    'validated',
                    'quarantined',
                    'failed'
                )),

            attempts INTEGER NOT NULL DEFAULT 0,
            output_path TEXT,
            input_tokens INTEGER DEFAULT 0,
            output_tokens INTEGER DEFAULT 0,
            elapsed_seconds REAL,
            error TEXT,

            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS recovery_jobs (
            recovery_id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL,
            page INTEGER,
            action TEXT NOT NULL,
            original_segment TEXT,
            details_json TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            attempts INTEGER NOT NULL DEFAULT 0,
            output_path TEXT,
            error TEXT,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY(job_id)
                REFERENCES correction_jobs(job_id)
        );

        CREATE TABLE IF NOT EXISTS run_config (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_correction_status
            ON correction_jobs(status);

        CREATE INDEX IF NOT EXISTS idx_document
            ON correction_jobs(document_sha256);

        CREATE INDEX IF NOT EXISTS idx_recovery_status
            ON recovery_jobs(status);
        """)

        config = {
            "model": "qwen4-35b",
            "prompt_version": "V7",
            "concurrency": "48",
            "strict_json_schema": "true",
            "adaptive_thinking": "true",
            "max_retries": "3",
            "available_ocr_pages": "2111344",
            "final_row_unit": "section",
            "final_shards": "4",
            "shard_balancing": "row_count",
            "mathematics": "LaTeX",
            "tables": "Markdown",
            "encoding": "UTF-8",
            "normalization": "NFC"
        }

        for key, value in config.items():

            conn.execute("""
                INSERT OR IGNORE INTO run_config
                (key, value)
                VALUES (?, ?)
            """, (key, value))

        conn.commit()

        print("===== QWEN CHECKPOINT =====")
        print("Database:", DB)
        print("Journal mode:",
              conn.execute("PRAGMA journal_mode").fetchone()[0])
        print("Integrity:",
              conn.execute("PRAGMA integrity_check").fetchone()[0])

        print("\n===== CONFIGURATION =====")

        for key, value in conn.execute(
            "SELECT key, value FROM run_config ORDER BY key"
        ):
            print(f"{key:<25} {value}")

        print("\nCheckpoint initialization: PASS")


if __name__ == "__main__":
    main()
