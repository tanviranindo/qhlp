#!/usr/bin/env python3
"""Full 4-model sweep: baseline DP + phase-aware DP + Pareto front for each
model in `data/profiles/`, plus the pruning rate and DP wall-time per run.

Output: CSV to stdout, summary table to stderr.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qhlp import CostModel, pareto_front, solve, solve_phase  # noqa: E402


PROFILES = [
    ("Qwen-0.5B", "qwen_0_5b.json", 24),
    ("Llama-3.2-1B", "llama_1b.json", 16),
    ("Qwen-1.5B", "example_qwen_1_5b.json", 28),
    ("Llama-3.2-3B", "llama_3b.json", 28),
]


def main() -> None:
    print("model,L,variant,latency_ms,accuracy,efficiency,pruning_rate,dp_ms,quant_plan")
    summary: list[tuple[str, int, float, float, float, int]] = []

    for model_name, fname, L in PROFILES:
        path = ROOT / "data" / "profiles" / fname
        cm = CostModel.from_json(path, num_layers=L)

        # 1. Baseline DP
        base = solve(cm)
        print(
            f"{model_name},{L},baseline,"
            f"{base.bottleneck_latency_s * 1000:.2f},"
            f"{base.accuracy_retention:.4f},"
            f"{base.pipeline_efficiency:.3f},"
            f"{base.pruning_rate:.4f},"
            f"{base.dp_solve_ms:.2f},"
            f'"{"/".join(base.quant_per_node)}"'
        )

        # 2. Phase-aware DP (blend α=0.3, the 1:2 prefill:decode ratio)
        phased = solve_phase(cm, alpha=0.3)
        plan_str = "+".join(
            f"{pp}|{tg}"
            for pp, tg in zip(phased.q_pp_per_node, phased.q_tg_per_node)
        )
        print(
            f"{model_name},{L},phase_aware_a0.3,"
            f"{phased.blended_objective * 1000:.2f},"
            f"{phased.accuracy_retention:.4f},"
            f"{(phased.tg_bottleneck_s and (sum([]) or phased.pp_bottleneck_s / phased.tg_bottleneck_s)):.3f},"
            f"NA,NA,"
            f'"{plan_str}"'
        )

        # 3. Pareto frontier
        pf = pareto_front(cm)
        for p in pf:
            print(
                f"{model_name},{L},pareto,"
                f"{p.bottleneck_latency_s * 1000:.2f},"
                f"{p.accuracy_retention:.4f},"
                f"{p.pipeline_efficiency:.3f},"
                f"{p.pruning_rate:.4f},"
                f"{p.dp_solve_ms:.2f},"
                f'"{"/".join(p.quant_per_node)}"'
            )

        summary.append(
            (
                model_name,
                L,
                base.bottleneck_latency_s * 1000,
                base.pruning_rate,
                base.dp_solve_ms,
                len(pf),
            )
        )

    print("\n--- summary (baseline DP) ---", file=sys.stderr)
    print(
        f"{'model':<18} {'L':>4} {'lat_ms':>8} {'prune':>7} {'dp_ms':>7} {'pareto':>7}",
        file=sys.stderr,
    )
    for name, L, lat, prune, dpms, pareto_n in summary:
        print(
            f"{name:<18} {L:>4d} {lat:>8.2f} {prune:>7.3f} {dpms:>7.2f} {pareto_n:>7d}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
