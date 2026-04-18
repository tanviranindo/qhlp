"""Pareto-frontier reporter over (latency, accuracy).

Instead of picking a single plan under a single accuracy threshold T, sweep T
across the retention values induced by the available quantization combinations
and return the set of non-dominated (latency, accuracy) plans. This lets an
operator pick any operating point without re-running the DP.
"""

from __future__ import annotations

from typing import Optional

from qhlp.cost_model import CostModel, Quant
from qhlp.dp_solver import DEFAULT_RETENTION, Plan, solve


def pareto_front(
    cost: CostModel,
    phase: str = "tg",
    retention: Optional[dict[Quant, float]] = None,
    n_thresholds: int = 25,
) -> list[Plan]:
    """Return the Pareto frontier of (bottleneck latency, accuracy retention).

    Sweeps accuracy_threshold from 0 to the maximum attainable retention and
    prunes dominated plans. A plan p dominates p' iff p.latency <= p'.latency
    AND p.accuracy >= p'.accuracy, with at least one strict inequality.
    """
    retention = retention or DEFAULT_RETENTION
    max_ret = max(retention.values())
    thresholds = [i * max_ret / max(n_thresholds - 1, 1) for i in range(n_thresholds)]

    candidates: list[Plan] = []
    seen: set[tuple[tuple[int, ...], tuple[str, ...]]] = set()
    for t in thresholds:
        plan = solve(cost, phase=phase, accuracy_threshold=t, retention=retention)
        if plan is None:
            continue
        key = (tuple(plan.layers_per_node), tuple(plan.quant_per_node))
        if key in seen:
            continue
        seen.add(key)
        candidates.append(plan)

    frontier: list[Plan] = []
    for p in candidates:
        dominated = False
        for q in candidates:
            if q is p:
                continue
            if (
                q.bottleneck_latency_s <= p.bottleneck_latency_s
                and q.accuracy_retention >= p.accuracy_retention
                and (
                    q.bottleneck_latency_s < p.bottleneck_latency_s
                    or q.accuracy_retention > p.accuracy_retention
                )
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(p)

    frontier.sort(key=lambda x: x.bottleneck_latency_s)
    return frontier
