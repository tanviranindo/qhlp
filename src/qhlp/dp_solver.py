"""Core QHLP dynamic-programming solver.

Jointly selects:
    (a) per-node layer partition boundaries along a fixed node ordering
    (b) per-node quantization level from a finite set Q

to minimise the steady-state pipeline stage latency (bottleneck).

Complexity:   O(L^2 * N * |Q|) time, O(L * N * |Q|) space.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf
from typing import Optional

from qhlp.cost_model import CostModel, Node, Quant


INF = float("inf")


@dataclass
class Plan:
    """Output of the DP: partition boundaries, per-node quantization, bottleneck latency."""

    layers_per_node: list[int]          # length N, sums to L
    quant_per_node: list[Quant]         # length N
    bottleneck_latency_s: float         # max over stages
    pipeline_efficiency: float          # mean/max stage ratio, in [0, 1]
    accuracy_retention: float           # weighted by layer count
    pruning_rate: float = 0.0           # fraction of (k, q) candidates pruned by C1
    dp_solve_ms: float = 0.0            # wall time of the DP itself

    def as_dict(self) -> dict:
        return {
            "layers_per_node": list(self.layers_per_node),
            "quant_per_node": list(self.quant_per_node),
            "bottleneck_latency_s": self.bottleneck_latency_s,
            "pipeline_efficiency": self.pipeline_efficiency,
            "accuracy_retention": self.accuracy_retention,
            "pruning_rate": self.pruning_rate,
            "dp_solve_ms": self.dp_solve_ms,
        }


# Default per-quant accuracy retention values (community GGUF benchmarks).
# Callers can override via the `retention` argument to solve().
DEFAULT_RETENTION: dict[Quant, float] = {
    "Q4_0": 0.90,
    "Q4_K_M": 0.93,
    "Q8_0": 0.999,
}


def solve(
    cost: CostModel,
    phase: str = "tg",
    accuracy_threshold: float = 0.0,
    retention: Optional[dict[Quant, float]] = None,
) -> Optional[Plan]:
    """Run the joint partition + quantization DP.

    Args:
        cost: CostModel instance with layer count L and node list of length N.
        phase: "pp" or "tg" — which inference phase the cost landscape reflects.
        accuracy_threshold: minimum weighted accuracy retention; plan rejected if below.
        retention: optional map {quant -> retention in [0,1]}; defaults to DEFAULT_RETENTION.

    Returns:
        Plan or None if no feasible assignment satisfies the accuracy threshold.
    """
    retention = retention or DEFAULT_RETENTION
    if accuracy_threshold > 0.0:
        return _solve_with_accuracy(cost, phase, accuracy_threshold, retention)
    return _solve_latency_only(cost, phase, retention)


def _solve_with_accuracy(
    cost: CostModel,
    phase: str,
    accuracy_threshold: float,
    retention: dict[Quant, float],
) -> Optional[Plan]:
    """Accuracy-constrained variant: enumerate per-node minimum-quality constraints.

    For each quantization q in Q, we run the latency DP restricted to per-node
    "use quant >= q by retention". Since there are only |Q| unique monotone
    constraints per node and we want the globally best feasible plan, we sweep
    all |Q|^N per-node min-quant combinations. For typical small-cluster
    settings (|Q| = 3, N = 4 -> 81 DP runs, each O(L^2 * N * |Q|)) the total
    cost remains polynomial.
    """
    from itertools import product

    quants = list(cost.quants())
    N = len(cost.nodes)
    best: Optional[Plan] = None
    for min_ret_tuple in product(quants, repeat=N):
        restricted = _solve_latency_only(
            cost, phase, retention, per_node_quant_floor=list(min_ret_tuple)
        )
        if restricted is None:
            continue
        if restricted.accuracy_retention < accuracy_threshold - 1e-12:
            continue
        if best is None or restricted.bottleneck_latency_s < best.bottleneck_latency_s:
            best = restricted
    return best


def _solve_latency_only(
    cost: CostModel,
    phase: str,
    retention: dict[Quant, float],
    per_node_quant_floor: Optional[list[Quant]] = None,
) -> Optional[Plan]:
    import time

    L = cost.L
    nodes = cost.nodes
    N = len(nodes)
    quants = list(cost.quants())

    # Allowed quantization indices per node, derived from the per-node floor.
    allowed: list[list[int]] = [list(range(len(quants))) for _ in nodes]
    if per_node_quant_floor is not None:
        assert len(per_node_quant_floor) == N
        for j, floor_q in enumerate(per_node_quant_floor):
            floor_ret = retention[floor_q]
            allowed[j] = [qi for qi, q in enumerate(quants) if retention[q] >= floor_ret - 1e-12]

    # Per-(node, quant) per-layer-count lookup: cost_per_k[j][q][k] = time for
    # node j to process k layers at quant q when feasible; INF otherwise.
    # Count pruning: a (j, q, k) triple with k >= 1 is pruned iff infeasible.
    total_triples = 0
    pruned_triples = 0
    t0 = time.perf_counter()
    cost_per_k: list[list[list[float]]] = [
        [[INF] * (L + 1) for _ in quants] for _ in nodes
    ]
    for j, node in enumerate(nodes):
        for qi in allowed[j]:
            per_layer = cost.layer_latency(node, quants[qi], phase)
            for k in range(1, L + 1):
                total_triples += 1
                if cost.fits(node, k, quants[qi]):
                    cost_per_k[j][qi][k] = k * per_layer
                else:
                    pruned_triples += 1

    # dp[i][j][q] = min over feasible configs of the MAX stage latency after placing
    # layers 1..i using nodes 1..j, with node j at quantization q.
    dp = [[[INF] * len(quants) for _ in range(N + 1)] for _ in range(L + 1)]
    parent = [[[None] * len(quants) for _ in range(N + 1)] for _ in range(L + 1)]

    for qi in range(len(quants)):
        dp[0][0][qi] = 0.0

    for i in range(1, L + 1):
        for j in range(1, N + 1):
            node_idx = j - 1
            for qi in allowed[node_idx]:
                best = INF
                best_k, best_prev_q = -1, -1
                for k in range(0, i):
                    stage = cost_per_k[node_idx][qi][i - k]
                    if stage == INF:
                        continue
                    if j == 1:
                        if k != 0:
                            continue
                        cand = stage
                        if cand < best:
                            best, best_k, best_prev_q = cand, k, qi
                    else:
                        for pqi in allowed[node_idx - 1]:
                            prev = dp[k][j - 1][pqi]
                            if prev == INF:
                                continue
                            cand = max(prev, stage)
                            if cand < best:
                                best, best_k, best_prev_q = cand, k, pqi
                if best < INF:
                    dp[i][j][qi] = best
                    parent[i][j][qi] = (best_k, best_prev_q)

    # Choose the quantization that minimises the final bottleneck latency on node N.
    best_final, best_qi = INF, -1
    for qi in range(len(quants)):
        if dp[L][N][qi] < best_final:
            best_final, best_qi = dp[L][N][qi], qi

    if best_qi < 0:
        return None

    # Reconstruct.
    layers_per_node: list[int] = []
    quant_per_node: list[Quant] = []
    i, j, qi = L, N, best_qi
    while j > 0:
        k, prev_qi = parent[i][j][qi]
        layers_per_node.append(i - k)
        quant_per_node.append(quants[qi])
        i, j, qi = k, j - 1, prev_qi
    layers_per_node.reverse()
    quant_per_node.reverse()

    stage_latencies = [
        cost_per_k[j][quants.index(q)][l]
        for j, (l, q) in enumerate(zip(layers_per_node, quant_per_node))
    ]
    max_stage = max(stage_latencies)
    mean_stage = sum(stage_latencies) / len(stage_latencies)
    efficiency = mean_stage / max_stage if max_stage > 0 else 0.0

    # Weighted-average accuracy retention.
    weighted_ret = sum(l * retention[q] for l, q in zip(layers_per_node, quant_per_node)) / L
    prune_rate = pruned_triples / total_triples if total_triples else 0.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return Plan(
        layers_per_node=layers_per_node,
        quant_per_node=quant_per_node,
        bottleneck_latency_s=max_stage,
        pipeline_efficiency=efficiency,
        accuracy_retention=weighted_ret,
        pruning_rate=prune_rate,
        dp_solve_ms=elapsed_ms,
    )
