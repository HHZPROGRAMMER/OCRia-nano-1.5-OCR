#!/usr/bin/env python3
"""Dataset Versioning, Historical Model Lineage & Release Comparison CLI.

Examples:
  PYTHONPATH=src python scripts/run_version_registry.py --bootstrap
  PYTHONPATH=src python scripts/run_version_registry.py --sync
  PYTHONPATH=src python scripts/run_version_registry.py --status
  PYTHONPATH=src python scripts/run_version_registry.py --compare CPT-v1.0.0 CPT-v1.0.1
  PYTHONPATH=src python scripts/run_version_registry.py --rollback CPT-v1.0.0
  PYTHONPATH=src python scripts/run_version_registry.py --page-provenance <doc_sha256> <page>
"""

import argparse
import json
import sys
import sqlite3
import time

from uzbek_corpus.db import exclusive_lock
from uzbek_corpus.pipeline.dataset_versioning import (
    REGISTRY_DB,
    bootstrap_versions_and_models,
    compare_dataset_releases,
    get_page_provenance,
    query_versioning_dashboard_metrics,
    rollback_dataset_release,
    sync_lineage_from_checkpoints,
    verify_historical_artifacts_incremental,
)


def main():
    parser = argparse.ArgumentParser(description="Uzbek Pretraining Corpus Dataset Versioning & Lineage CLI")
    parser.add_argument("--bootstrap", action="store_true", help="Initialize registry tables, models, versions & CHANGELOG")
    parser.add_argument("--sync", action="store_true", help="Run incremental zero-API-call lineage sync from checkpoints")
    parser.add_argument("--verify-provenance", action="store_true", help="Incrementally audit historical artifact files on disk (zero API calls)")
    parser.add_argument("--batch-jobs", type=int, default=2000, help="Number of jobs per provenance verification batch")
    parser.add_argument("--sleep-per-100", type=float, default=0.05, help="Pacing sleep seconds per 100 jobs audited")
    parser.add_argument("--watch", action="store_true", help="Continuously sync lineage & verify historical provenance incrementally")
    parser.add_argument("--poll-interval", type=int, default=120, help="Watch poll interval in seconds")
    parser.add_argument("--status", action="store_true", help="Print current versioning & lineage status JSON")
    parser.add_argument("--compare", nargs=2, metavar=("REL_A", "REL_B"), help="Compare two semantic dataset releases")
    parser.add_argument("--rollback", metavar="REL_ID", help="Non-destructively roll back active release pointer")
    parser.add_argument("--page-provenance", nargs=2, metavar=("DOC_SHA256", "PAGE"), help="Show full per-page provenance JSON")
    args = parser.parse_args()

    if args.bootstrap:
        out = bootstrap_versions_and_models()
        print(json.dumps(out, ensure_ascii=False, indent=2))

    if args.sync:
        out = sync_lineage_from_checkpoints()
        print(json.dumps(out, ensure_ascii=False, indent=2))

    if args.verify_provenance and not args.watch:
        out = verify_historical_artifacts_incremental(
            batch_jobs=args.batch_jobs,
            sleep_per_100=args.sleep_per_100,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))

    if args.compare:
        diff = compare_dataset_releases(args.compare[0], args.compare[1])
        print(json.dumps(diff, ensure_ascii=False, indent=2))

    if args.rollback:
        res = rollback_dataset_release(args.rollback)
        print(json.dumps(res, ensure_ascii=False, indent=2))

    if args.page_provenance:
        prov = get_page_provenance(args.page_provenance[0], int(args.page_provenance[1]))
        print(json.dumps(prov, ensure_ascii=False, indent=2))

    if args.status or not any([args.bootstrap, args.sync, args.verify_provenance, args.watch, args.compare, args.rollback, args.page_provenance]):
        st = query_versioning_dashboard_metrics()
        print(json.dumps(st, ensure_ascii=False, indent=2))

    if args.watch:
        while True:
            try:
                with exclusive_lock(REGISTRY_DB.parent / "lineage_sync.lock"):
                    out = sync_lineage_from_checkpoints(verify_sample_size=0)
                    v_note = ""
                    if args.verify_provenance:
                        vout = verify_historical_artifacts_incremental(
                            batch_jobs=args.batch_jobs,
                            sleep_per_100=args.sleep_per_100,
                        )
                        s = vout["summary"]
                        pc = s.get("provenance_confidence", {})
                        v_note = (
                            f" | audited_jobs={vout['jobs_audited']} rem_jobs={vout['remaining_unverified_jobs']:,} "
                            f"exact={pc.get('EXACTLY_VERIFIED', 0):,} timeline={pc.get('TIMELINE_INFERRED', 0):,} "
                            f"unk={pc.get('UNKNOWN', 0):,} conflict={pc.get('CONFLICTING_EVIDENCE', 0):,}"
                        )
                    else:
                        s = out["summary"]
                    pm = s["mutually_exclusive_primary_models"]
                    print(
                        f"[version_registry] synced_jobs={out['jobs_synced']} total_pages={s['total_registered_unique_pages']:,} "
                        f"qwen={pm['qwen4_35b']:,} zm_v41={pm['zehnmind_26b_v41']:,} unk={pm['unknown']:,}{v_note} ({out['elapsed_sec']}s)",
                        flush=True,
                    )
            except BlockingIOError:
                print("[version_registry] Registry writer is busy; retrying next poll", flush=True)
            except sqlite3.OperationalError as error:
                if getattr(error, "sqlite_errorcode", 0) & 0xff not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise
                print(f"[version_registry] SQLite writer is busy; retrying from checkpoint: {error}", flush=True)
            time.sleep(max(15, args.poll_interval))


if __name__ == "__main__":
    main()
