#!/usr/bin/env python3
"""Demo runner: load the example profile and print all three solver outputs.

Usage:
    PYTHONPATH=src python3 scripts/run_example.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qhlp import CostModel, pareto_front, solve, solve_phase  # noqa: E402


def main() -> None:
    profile = ROOT / "data" / "profiles" / "example_qwen_1_5b.json"
    cm = CostModel.from_json(profile, num_layers=28)

    plan = solve(cm)
    print("=" * 72)
    print("Baseline joint DP (tg-phase objective, no accuracy constraint)")
    print("=" * 72)
    print(f"  layers/node : {plan.layers_per_node}")
    print(f"  quant/node  : {plan.quant_per_node}")
    print(f"  bottleneck  : {plan.bottleneck_latency_s * 1000:.2f} ms")
    print(f"  efficiency  : {plan.pipeline_efficiency:.3f}")
    print(f"  accuracy    : {plan.accuracy_retention:.4f}")

    pp = solve_phase(cm, alpha=0.3)
    print()
    print("=" * 72)
    print("Phase-aware DP (alpha=0.3, q_pp and q_tg per node)")
    print("=" * 72)
    print(f"  layers/node : {pp.layers_per_node}")
    print(f"  q_pp/node   : {pp.q_pp_per_node}")
    print(f"  q_tg/node   : {pp.q_tg_per_node}")
    print(f"  pp bottle.  : {pp.pp_bottleneck_s * 1000:.2f} ms")
    print(f"  tg bottle.  : {pp.tg_bottleneck_s * 1000:.2f} ms")
    print(f"  blended obj : {pp.blended_objective * 1000:.2f} ms")

    pf = pareto_front(cm)
    print()
    print("=" * 72)
    print(f"Pareto frontier over (latency, accuracy) — {len(pf)} plans")
    print("=" * 72)
    for p in pf:
        print(
            f"  lat={p.bottleneck_latency_s * 1000:6.2f} ms  "
            f"acc={p.accuracy_retention:.4f}  q={p.quant_per_node}"
        )


if __name__ == "__main__":
    main()
