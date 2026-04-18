"""Phase-aware QHLP: each node selects separate quantization for prompt-processing
(pp) and token-generation (tg) phases.

Motivation: llama-bench profiling across 48 configurations shows Q8_0 is 1.7-2.2x
faster than Q4_0 for pp (less dequantization overhead), while Q4_0 is often faster
for tg (less memory-bandwidth pressure). A single quantization choice per node
cannot exploit both regimes simultaneously. The baseline DP picks one q per node;
this extension picks (q_pp, q_tg) jointly, subject to memory = max(|q_pp|, |q_tg|)
being feasible on the node.

Complexity:   O(L^2 * N * |Q|^3) time, O(L * N * |Q|^2) space.
            (Extra |Q| factor because the DP state is 2D over quantizations.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from qhlp.cost_model import CostModel, Quant
from qhlp.dp_solver import DEFAULT_RETENTION

INF = float("inf")


@dataclass
class PhasePlan:
    layers_per_node: list[int]
    q_pp_per_node: list[Quant]
    q_tg_per_node: list[Quant]
    pp_bottleneck_s: float
    tg_bottleneck_s: float
    blended_objective: float
    alpha: float
    accuracy_retention: float

    def as_dict(self) -> dict:
        return {
            "layers_per_node": list(self.layers_per_node),
            "q_pp_per_node": list(self.q_pp_per_node),
            "q_tg_per_node": list(self.q_tg_per_node),
            "pp_bottleneck_s": self.pp_bottleneck_s,
            "tg_bottleneck_s": self.tg_bottleneck_s,
            "blended_objective": self.blended_objective,
            "alpha": self.alpha,
            "accuracy_retention": self.accuracy_retention,
        }


def solve_phase(
    cost: CostModel,
    alpha: float = 0.3,
    accuracy_threshold: float = 0.0,
    retention: Optional[dict[Quant, float]] = None,
) -> Optional[PhasePlan]:
    """Joint (partition, q_pp-per-node, q_tg-per-node) DP.

    Objective: alpha * max(pp_stage_latencies) + (1 - alpha) * max(tg_stage_latencies)
    where alpha is the expected prefill fraction of a request
    (e.g. 0.3 for a 1:2 prefill:generation request profile).

    Args:
        cost: CostModel.
        alpha: blend weight on pp bottleneck; 0 = pure tg, 1 = pure pp.
        accuracy_threshold: minimum weighted retention; plan rejected if below.
        retention: quant -> retention map; defaults to community GGUF values.
    """
    retention = retention or DEFAULT_RETENTION
    L, nodes = cost.L, cost.nodes
    N = len(nodes)
    quants = list(cost.quants())
    Q = len(quants)

    # Per-(node, quant, phase) per-layer latency in seconds.
    lat_pp = [[cost.layer_latency(nodes[j], quants[qi], "pp") for qi in range(Q)] for j in range(N)]
    lat_tg = [[cost.layer_latency(nodes[j], quants[qi], "tg") for qi in range(Q)] for j in range(N)]

    # Memory feasibility table: feasible[j][pq][tq][k] = True iff node j can hold
    # k layers with weights at max(quants[pq], quants[tq]). We assume layer_bytes
    # is monotone in a notional precision ordering; simply take the max bytes.
    feasible = [[[[False] * (L + 1) for _ in range(Q)] for _ in range(Q)] for _ in range(N)]
    for j in range(N):
        for pq in range(Q):
            for tq in range(Q):
                for k in range(L + 1):
                    fits_pp = cost.fits(nodes[j], k, quants[pq])
                    fits_tg = cost.fits(nodes[j], k, quants[tq])
                    feasible[j][pq][tq][k] = fits_pp and fits_tg

    # dp[i][j][pq][tq] = min over configurations of the blended bottleneck, ending
    # at node j processing layers ending at index i with quants (pq, tq). We track
    # pp_best and tg_best alongside, because blended objective needs both maxes.
    dp = [[[[(INF, INF, INF)] * Q for _ in range(Q)] for _ in range(N + 1)] for _ in range(L + 1)]
    parent = [[[[None] * Q for _ in range(Q)] for _ in range(N + 1)] for _ in range(L + 1)]
    for pq in range(Q):
        for tq in range(Q):
            dp[0][0][pq][tq] = (0.0, 0.0, 0.0)

    for i in range(1, L + 1):
        for j in range(1, N + 1):
            node_idx = j - 1
            for pq in range(Q):
                for tq in range(Q):
                    best_obj, best_pp, best_tg = INF, INF, INF
                    best_k, best_ppq, best_ptq = -1, -1, -1
                    for k in range(0, i):
                        span = i - k
                        if not feasible[node_idx][pq][tq][span]:
                            continue
                        stage_pp = span * lat_pp[node_idx][pq]
                        stage_tg = span * lat_tg[node_idx][tq]
                        if j == 1:
                            if k != 0:
                                continue
                            new_pp = stage_pp
                            new_tg = stage_tg
                            obj = alpha * new_pp + (1 - alpha) * new_tg
                            if obj < best_obj:
                                best_obj, best_pp, best_tg = obj, new_pp, new_tg
                                best_k, best_ppq, best_ptq = k, pq, tq
                        else:
                            for ppq in range(Q):
                                for ptq in range(Q):
                                    prev = dp[k][j - 1][ppq][ptq]
                                    if prev[0] == INF:
                                        continue
                                    new_pp = max(prev[1], stage_pp)
                                    new_tg = max(prev[2], stage_tg)
                                    obj = alpha * new_pp + (1 - alpha) * new_tg
                                    if obj < best_obj:
                                        best_obj, best_pp, best_tg = obj, new_pp, new_tg
                                        best_k, best_ppq, best_ptq = k, ppq, ptq
                    if best_obj < INF:
                        dp[i][j][pq][tq] = (best_obj, best_pp, best_tg)
                        parent[i][j][pq][tq] = (best_k, best_ppq, best_ptq)

    # Final selection.
    best_obj, best_pp, best_tg = INF, INF, INF
    best_pq, best_tq = -1, -1
    for pq in range(Q):
        for tq in range(Q):
            obj, pp, tg = dp[L][N][pq][tq]
            if obj < best_obj:
                best_obj, best_pp, best_tg = obj, pp, tg
                best_pq, best_tq = pq, tq
    if best_pq < 0:
        return None

    layers_per_node: list[int] = []
    q_pp_per_node: list[Quant] = []
    q_tg_per_node: list[Quant] = []
    i, j, pq, tq = L, N, best_pq, best_tq
    while j > 0:
        k, ppq, ptq = parent[i][j][pq][tq]
        layers_per_node.append(i - k)
        q_pp_per_node.append(quants[pq])
        q_tg_per_node.append(quants[tq])
        i, j, pq, tq = k, j - 1, ppq, ptq
    layers_per_node.reverse()
    q_pp_per_node.reverse()
    q_tg_per_node.reverse()

    # Accuracy retention uses the tg quantization (dominant for user-facing latency).
    weighted_ret = sum(l * retention[q] for l, q in zip(layers_per_node, q_tg_per_node)) / L
    if weighted_ret < accuracy_threshold:
        return None

    return PhasePlan(
        layers_per_node=layers_per_node,
        q_pp_per_node=q_pp_per_node,
        q_tg_per_node=q_tg_per_node,
        pp_bottleneck_s=best_pp,
        tg_bottleneck_s=best_tg,
        blended_objective=best_obj,
        alpha=alpha,
        accuracy_retention=weighted_ret,
    )
