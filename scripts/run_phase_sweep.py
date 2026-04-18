#!/usr/bin/env python3
"""Phase-aware DP sweep across prefill:generation ratios.

Emits CSV: per (model, alpha) row with blended latency, pp/tg bottlenecks,
per-node (q_pp, q_tg) picks, and asymmetry count.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qhlp import CostModel, solve, solve_phase  # noqa: E402

PROFILES = [
    ("Qwen-0.5B", "qwen_0_5b.json", 24),
    ("Llama-3.2-1B", "llama_1b.json", 16),
    ("Qwen-1.5B", "example_qwen_1_5b.json", 28),
    ("Llama-3.2-3B", "llama_3b.json", 28),
]

# alpha = prefill fraction of the blended objective.
# ratios prefill:generation -> alpha:
#   1:1 -> 0.50, 1:2 -> 0.33, 1:4 -> 0.20, 2:1 -> 0.67
RATIOS = [("1:4", 0.20), ("1:2", 0.33), ("1:1", 0.50), ("2:1", 0.67)]


def main() -> None:
    print("model,L,ratio,alpha,baseline_ms,phase_ms,speedup,"
          "pp_bottleneck_ms,tg_bottleneck_ms,asym_nodes,plan")
    for model_name, fname, L in PROFILES:
        cm = CostModel.from_json(ROOT / "data" / "profiles" / fname, num_layers=L)
        base = solve(cm)
        base_ms = base.bottleneck_latency_s * 1000
        for ratio, alpha in RATIOS:
            p = solve_phase(cm, alpha=alpha)
            if p is None:
                continue
            phase_ms = p.blended_objective * 1000
            speedup = base_ms / phase_ms if phase_ms > 0 else 0.0
            asym = sum(
                1 for pp, tg in zip(p.q_pp_per_node, p.q_tg_per_node) if pp != tg
            )
            plan = "+".join(
                f"{pp}|{tg}" for pp, tg in zip(p.q_pp_per_node, p.q_tg_per_node)
            )
            print(
                f"{model_name},{L},{ratio},{alpha:.2f},"
                f"{base_ms:.2f},{phase_ms:.2f},{speedup:.3f},"
                f"{p.pp_bottleneck_s*1000:.2f},{p.tg_bottleneck_s*1000:.2f},"
                f'{asym},"{plan}"'
            )


if __name__ == "__main__":
    main()
