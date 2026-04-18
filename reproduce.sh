#!/usr/bin/env bash
# One-command reproduction.
#
# Re-runs the parameter sweeps into a temp directory, then runs
# verify_results.py to confirm the fresh outputs still match the
# checked-in numerical reference at data/expected_results.txt.
# Exits non-zero if anything drifts.
#
# Wall-clock: < 30 seconds without migration; ~90 seconds with.
# Dependencies: python3 >= 3.10; no third-party packages required.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "== 1/4  Baseline + Pareto sweep across 4 profiles =="
python3 scripts/run_full_sweep.py > "$TMP/2026-04-18_sweep.csv"

echo "== 2/4  Phase-aware DP sweep across 4 prefill:decode ratios =="
python3 scripts/run_phase_sweep.py > "$TMP/2026-04-18_phase_sweep.csv"

echo "== 3/4  Migration-time harness =="
if [[ "${QHLP_RUN_MIGRATION:-0}" == "1" ]]; then
    python3 scripts/measure_migration_local.py \
        > "$TMP/2026-04-18_migration.csv"
    echo "   --- measured migration CSV (timing-sensitive, will vary) ---"
    cat "$TMP/2026-04-18_migration.csv"
else
    cp data/results/2026-04-18_migration.csv "$TMP/"
    echo "   skipped; using committed CSV for the verifier"
    echo "   set QHLP_RUN_MIGRATION=1 to re-measure"
fi

echo "== 4/4  Cross-check fresh outputs against the reference =="
python3 scripts/verify_results.py --results-dir "$TMP"

echo
echo "OK: all sweeps reproduced and the reference matches."
