#!/usr/bin/env python3
"""Cross-check the committed CSVs under data/results/ against the
checked-in numerical reference at data/expected_results.txt. Exits
non-zero on any mismatch so this can run in CI.

Each block states the expected value, the CSV-derived value, and the
absolute tolerance applied.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = ROOT / "data" / "expected_results.txt"
DEFAULT_RES = ROOT / "data" / "results"


def load_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)


def approx(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RES,
                    help="directory holding the CSV files (default: data/results)")
    ap.add_argument("--sweep", default="2026-04-18_sweep.csv")
    ap.add_argument("--migration", default="2026-04-18_migration.csv")
    ap.add_argument("--phase", default="2026-04-18_phase_sweep.csv")
    args = ap.parse_args()

    if not EXPECTED.exists():
        fail(f"missing reference file: {EXPECTED}")
        return 2
    expected = EXPECTED.read_text()
    print(f"verifying against: {EXPECTED}")
    sweep = load_csv(args.results_dir / args.sweep)
    mig = load_csv(args.results_dir / args.migration)
    phase = load_csv(args.results_dir / args.phase)

    errors = 0

    base_rates = {
        r["model"]: float(r["pruning_rate"])
        for r in sweep
        if r["variant"] == "baseline"
    }
    expected_base = {
        "Qwen-0.5B": 0.0000,
        "Llama-3.2-1B": 0.0000,
        "Qwen-1.5B": 0.0417,
        "Llama-3.2-3B": 0.1458,
    }
    for m, v in expected_base.items():
        if not approx(base_rates.get(m, -1), v, 0.001):
            fail(f"baseline pruning_rate[{m}] = {base_rates.get(m)} != {v}")
            errors += 1

    llama3b_top_acc = max(
        (r for r in sweep if r["model"] == "Llama-3.2-3B" and r["variant"] == "pareto"),
        key=lambda r: float(r["accuracy"]),
    )
    top_prune = float(llama3b_top_acc["pruning_rate"])
    if "0.205" not in expected:
        fail("expected_results no longer cites Llama-3B Pareto pruning at top accuracy (~0.205)")
        errors += 1
    if not approx(top_prune, 0.2054, 0.001):
        fail(f"Llama-3B top-accuracy pruning = {top_prune} != ~0.2054")
        errors += 1

    mig100 = {int(r["size_mb"]): float(r["seconds"]) for r in mig if int(r["rate_mbit"]) == 100}
    for sz, exp in {116: 8.73, 232: 18.46, 464: 37.92}.items():
        got = mig100.get(sz)
        if got is None or not approx(got, exp, 0.02):
            fail(f"migration 100Mbps size={sz}MB: got {got}, expect ~{exp}")
            errors += 1
        if f"{exp:.2f}" not in expected:
            fail(f"expected_results dropped migration figure {exp:.2f} s")
            errors += 1

    speedups = [float(r["speedup"]) for r in phase]
    lo, hi = min(speedups), max(speedups)
    m = re.search(r"(\d+\.\d+)x.*?(\d+\.\d+)x", expected)
    if m:
        plo, phi = float(m.group(1)), float(m.group(2))
        if not (approx(plo, lo, 0.01) and approx(phi, hi, 0.01)):
            fail(
                f"phase-aware speedup range in reference = {plo}x-{phi}x; "
                f"CSV says {lo:.3f}x-{hi:.3f}x"
            )
            errors += 1
    else:
        fail("could not locate phase-aware speedup range in expected_results")
        errors += 1

    if not all(int(r["asym_nodes"]) >= 3 for r in phase):
        fail("asym_nodes < 3 on at least one row")
        errors += 1
    for r in phase:
        for node in r["plan"].split("+"):
            pp, tg = node.split("|")
            if pp != tg and not (pp == "Q8_0" and tg == "Q4_0"):
                fail(f"unexpected asymmetry {pp}|{tg} in {r['model']} {r['ratio']}")
                errors += 1

    if errors == 0:
        print("OK: all CSVs match the checked-in reference.")
        return 0
    print(f"{errors} mismatch(es).", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
