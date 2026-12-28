import json
import os
from functools import lru_cache
from pathlib import Path

import jsonschema
from dotenv import dotenv_values

from uzbek_corpus.inference_concurrency import CORRECTION_SLOTS
from uzbek_corpus.model_guard import (
    ALLOWED_MODEL,
    ALLOWED_MODEL_DISPLAY,
    AUTOMATIC_MODEL_SWITCHING,
    FAIL_CLOSED,
    MODEL_FALLBACK_ALLOWED,
    QWEN_REQUESTS_ALLOWED,
    ZEHNMIND_V4_ALLOWED,
    set_audit_path,
    validate_model,
)

# Repository root (resolved reliably regardless of working directory)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
PROMPT_PATH = CONFIG_DIR / "prompts" / "ocr_correction_v7.txt"
SCHEMA_PATH = CONFIG_DIR / "schemas" / "ocr_response_v1.json"
ENV_PATH = PROJECT_ROOT / ".env"

# External SSD data & checkpoint paths
ROOT = Path(os.environ.get("UZBEK_CORPUS_ROOT", "/mnt/external_ssd/OCR_llama_index"))

OCR_DB = ROOT / "checkpoints/ocria_nano_v1.sqlite"
OCR_LOCK = ROOT / "checkpoints/ocria_engine.lock"
OCR_RECOVERY_DIR = ROOT / "recovery/ocria_nano"

MANIFEST_DIR = ROOT / "processed/qwen_input"
MANIFEST = MANIFEST_DIR / "ocr_manifest.jsonl"

DB = ROOT / "checkpoints/qwen_production_v7_4pages.sqlite"
LOCK = ROOT / "checkpoints/qwen_production.lock"
ORCHESTRATOR_LOCK = ROOT / "checkpoints/qwen_orchestrator.lock"

QUALITY_DB = ROOT / "checkpoints/quality_pipeline_v1.sqlite"
QUALITY_LOCK = ROOT / "checkpoints/quality_pipeline.lock"
QUALITY_CANDIDATES_DIR = ROOT / "processed/quality_candidates_v1"

LEGACY_CORRECTION_OUTPUT = ROOT / "processed/qwen_production_v7_4pages"
# New correction results can be written to another volume (absolute paths are
# stored in correction_jobs.output_path, which every downstream reader uses).
CORRECTION_OUTPUT = Path(os.environ.get("UZBEK_CORPUS_CORRECTION_OUTPUT", str(LEGACY_CORRECTION_OUTPUT)))
TEXT_RECOVERY_OUTPUT = ROOT / "processed/qwen_recovery_production"
VISION_RECOVERY_OUTPUT = ROOT / "processed/qwen_vision_recovery"
SOURCE_EVIDENCE_OUTPUT = ROOT / "processed/source_evidence"
SOURCE_AWARE_OUTPUT = ROOT / "processed/source_aware_recovery"
COLUMN_RECOVERY_OUTPUT = ROOT / "processed/qwen_column_recovery"

LOGS_DIR = ROOT / "logs/qwen_production"
LIVE_STATS_PATH = LOGS_DIR / "live_worker_stats.json"
API_AUDIT_PATH = LOGS_DIR / "zehnmind_v41_api_audit.jsonl"
ZEHNMIND_CUMULATIVE_STATS_PATH = LOGS_DIR / "zehnmind_v41_cumulative_stats.json"
set_audit_path(API_AUDIT_PATH)
REPORTS_DIR = ROOT / "reports"
FINAL_DATASET_DIR = ROOT / "final_dataset"
MILESTONE_1M_DIR = FINAL_DATASET_DIR / "milestone_1m"
MILESTONE_1M_DB = MILESTONE_1M_DIR / "export_checkpoint.sqlite"
MILESTONE_1M_LOCK = ROOT / "checkpoints/milestone_1m_export.lock"
MILESTONE_TARGET_PAGES = 1_000_000
DEFAULT_LOCAL_TOKENIZER_CANDIDATES = [
    "/home/intern/hasan_uzbek_ocr/models/Qwen4-35B-A3B-NVFP4",
    "/home/intern/.cache/huggingface/hub/models--google--gemma-4-12B",
    "/home/intern/.cache/huggingface/hub/models--Qwen--Qwen3-8B",
]

# Production constants — strictly locked to verified ZehnMind-26B V4.1
MODEL = ALLOWED_MODEL
REPORTED_CONTEXT_WINDOW = 131_072
INITIAL_CONCURRENCY = 8
DEFAULT_CONCURRENCY = CORRECTION_SLOTS
ALLOWED_CONCURRENCIES = [4, 8, 12, 16, 24, 32, 40, 48]
HISTORICAL_QWEN_CORRECTED_PAGES = 725_849
MAX_PAGES_PER_JOB = 4
MAX_CHARS_PER_JOB = 10_000
MAX_TOKENS = 16_384
MAX_ATTEMPTS = 3
SEND_LAYOUT_CONTEXT = False
MIN_FREE_DISK_BYTES = 10 * 1024**3

TOTAL_UNIQUE_PAGES = 2_111_415
TOTAL_OCR_PAGES = 2_111_344

TABLE_PROTECTION_RULES = """

MANDATORY TABLE PRESERVATION RULES:

1. Preserve every original table row and column.
2. Never invent missing cells or numerical values.
3. Preserve table captions and numbering.
4. Preserve all units, decimal separators, signs,
   mathematical expressions and technical symbols.
5. Preserve meaningful empty cells.
6. Distinguish empty cells from merged cells.
7. Place shared merged-cell information at its
   correct parent row when its scope is clear.
8. Never move a shared value into an unrelated row.
9. Preserve operation numbers, identifiers and codes,
   including leading zeros such as 005 and 010.
10. Every Markdown row must have the same number
    of columns as the header.
11. Do not summarize or shorten tables.
12. If cell alignment or merged-cell scope is
    uncertain, report NEEDS_IMAGE_REVIEW.
13. If a table continues on another page,
    preserve its available content and report
    unresolved continuation.
14. Do not reconstruct missing values by guessing.

"""


@lru_cache(maxsize=1)
def load_api_config():
    cfg = dotenv_values(ENV_PATH)
    key = cfg.get("API_KEY") or os.environ.get("API_KEY")
    url = (
        cfg.get("BASE_URL")
        or cfg.get("API_URL")
        or os.environ.get("BASE_URL")
        or os.environ.get("API_URL")
    )
    if not key or not url:
        raise RuntimeError(f"API_KEY and BASE_URL must be configured in {ENV_PATH}")

    url = url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    models_url = url.removesuffix("/chat/completions") + "/models"
    # Intentionally ignore MODEL_NAME from .env / os.environ (which may contain qwen4-35b).
    model = validate_model(ALLOWED_MODEL)
    return {
        "api_key": key,
        "chat_url": url,
        "models_url": models_url,
        "model": model,
        "allowed_model": ALLOWED_MODEL,
        "display_model": ALLOWED_MODEL_DISPLAY,
        "qwen_requests_allowed": QWEN_REQUESTS_ALLOWED,
        "zehnmind_v4_allowed": ZEHNMIND_V4_ALLOWED,
        "model_fallback_allowed": MODEL_FALLBACK_ALLOWED,
        "automatic_model_switching": AUTOMATIC_MODEL_SWITCHING,
        "fail_closed": FAIL_CLOSED,
    }


@lru_cache(maxsize=1)
def load_prompt(include_table_protection=True):
    text = PROMPT_PATH.read_text(encoding="utf-8")
    if include_table_protection:
        text += TABLE_PROTECTION_RULES
    return text


@lru_cache(maxsize=1)
def load_schema():
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_schema_validator():
    return jsonschema.Draft202012Validator(load_schema())
