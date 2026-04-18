"""Activation-quantization-aware joint DP.

Extends the baseline DP with a third decision variable: per-edge activation
quantization in {FP32, FP16, INT8}. On 100 Mbps links, communication is the
dominant cost for large activation tensors; lowering activation precision
can cut comm time 2-4x at the cost of a small accuracy penalty.

State:   dp[i][j][q][a]  -- min bottleneck latency to cover layers 1..i
                            with node j as the last stage, at weight quant q,
                            emitting activations at quant a to stage j+1.

Complexity:  O(L^2 * N * |Q| * |A|) time,  O(L * N * |Q| * |A|) space.

NOTE: ACTIVATION_RETENTION below is a literature order-of-magnitude
PLACEHOLDER (e.g. SmoothQuant reports <0.5% accuracy drop for INT8
activations on most transformer layers). The communication-cost arithmetic
is exact, but the per-format accuracy numbers should be replaced with
measured perplexity ratios on your own models before being treated as
ground truth. Until then this module is a structural scaffold for the
joint optimisation, not an accuracy claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from qhlp.cost_model import CostModel, Quant
from qhlp.dp_solver import DEFAULT_RETENTION

ActQuant = Literal["FP32", "FP16", "INT8"]

# Bytes per element for each activation format.
ACT_BYTES: dict[ActQuant, int] = {"FP32": 4, "FP16": 2, "INT8": 1}

# PLACEHOLDER accuracy retention for each activation format.
# Literature order-of-magnitude values; replace with per-model measured
# perplexity ratios before treating these numbers as ground truth.
ACTIVATION_RETENTION: dict[ActQuant, float] = {
    "FP32": 1.000,
    "FP16": 0.999,
    "INT8": 0.990,
}

INF = float("inf")


@dataclass
class ActQuantPlan:
    layers_per_node: list[int]
    quant_per_node: list[Quant]
    act_quant_per_edge: list[ActQuant]  # length N-1: edge j -> j+1
    bottleneck_latency_s: float
    weight_accuracy_retention: float
    activation_accuracy_retention: float
    combined_accuracy_retention: float

    def as_dict(self) -> dict:
        return {
            "layers_per_node": list(self.layers_per_node),
            "quant_per_node": list(self.quant_per_node),
            "act_quant_per_edge": list(self.act_quant_per_edge),
            "bottleneck_latency_s": self.bottleneck_latency_s,
            "weight_accuracy_retention": self.weight_accuracy_retention,
            "activation_accuracy_retention": self.activation_accuracy_retention,
            "combined_accuracy_retention": self.combined_accuracy_retention,
        }


def _edge_latency(
    act_bytes: int,
    n_elements: int,
    link_mbps: float,
) -> float:
    """Activation transfer latency in seconds, given the raw element count
    and link bandwidth. n_elements = hidden_dim * batch * seq_len for one
    stage boundary; caller is responsible for that product."""
    bits = act_bytes * n_elements * 8
    bps = link_mbps * 1_000_000
    return bits / bps if bps > 0 else INF


def solve_with_activation_quant(
    cost: CostModel,
    activation_elements: int,
    link_mbps_between: Optional[list[float]] = None,
    accuracy_threshold: float = 0.0,
    retention: Optional[dict[Quant, float]] = None,
    act_retention: Optional[dict[ActQuant, float]] = None,
    allowed_act_quants: Optional[list[ActQuant]] = None,
) -> Optional[ActQuantPlan]:
    """Joint (partition, per-node weight quant, per-edge activation quant) DP.

    Args:
        cost: CostModel with per-node compute profiles (as in dp_solver).
        activation_elements: number of float elements per activation
            tensor at a pipeline boundary. For a standard transformer with
            hidden size H, batch B, sequence length S at the cut, this is
            H * B * S. Supplied by caller because CostModel doesn't know
            the runtime shape.
        link_mbps_between: length-(N-1) list of link bandwidths between
            consecutive nodes. Defaults to 1000 Mbps for every edge.
        accuracy_threshold: minimum combined retention; plan rejected below.
        retention: quant -> retention map; defaults to DEFAULT_RETENTION.
        act_retention: activation format -> retention; defaults to
            ACTIVATION_RETENTION (PLACEHOLDER, see module docstring).
        allowed_act_quants: list of activation formats to consider; defaults
            to ["FP32", "FP16", "INT8"].
    """
    retention = retention or DEFAULT_RETENTION
    act_retention = act_retention or ACTIVATION_RETENTION
    allowed_act_quants = allowed_act_quants or ["FP32", "FP16", "INT8"]

    L, nodes = cost.L, cost.nodes
    N = len(nodes)
    quants = list(cost.quants())
    Q = len(quants)
    A = len(allowed_act_quants)

    if link_mbps_between is None:
        link_mbps_between = [1000.0] * max(0, N - 1)
    if len(link_mbps_between) != max(0, N - 1):
        raise ValueError(
            f"link_mbps_between must have length N-1={N-1}, "
            f"got {len(link_mbps_between)}"
        )

    # Per-(node, quant) per-layer compute time. Token-generation phase is the
    # user-facing bottleneck, matching baseline dp_solver.
    lat = [[cost.layer_latency(nodes[j], quants[qi], "tg") for qi in range(Q)] for j in range(N)]

    # Per-(edge, activation-quant) transfer latency.
    edge_lat = [
        [
            _edge_latency(
                ACT_BYTES[allowed_act_quants[a]], activation_elements, link_mbps_between[e]
            )
            for a in range(A)
        ]
        for e in range(max(0, N - 1))
    ]

    # dp[i][j][q][a] = min bottleneck latency covering layers 1..i, last node j,
    # weight quant q on that node, activation quant a emitted from that node
    # (unused if j == N). For j == N we keep a as a placeholder (use slot 0).
    dp = [[[[INF] * A for _ in range(Q)] for _ in range(N + 1)] for _ in range(L + 1)]
    parent = [[[[None] * A for _ in range(Q)] for _ in range(N + 1)] for _ in range(L + 1)]
    for q in range(Q):
        for a in range(A):
            dp[0][0][q][a] = 0.0

    for i in range(1, L + 1):
        for j in range(1, N + 1):
            node_idx = j - 1
            for q in range(Q):
                for a in range(A):
                    best = INF
                    best_k, best_pq, best_pa = -1, -1, -1
                    for k in range(0, i):
                        span = i - k
                        if not cost.fits(nodes[node_idx], span, quants[q]):
                            continue
                        stage = span * lat[node_idx][q]
                        if j == 1:
                            if k != 0:
                                continue
                            new_bn = stage
                            # First node emits activation to the next stage
                            # using its own `a`; edge cost added on transition.
                            if new_bn < best:
                                best = new_bn
                                best_k, best_pq, best_pa = k, q, a
                        else:
                            edge = edge_lat[j - 2][a]
                            for pq in range(Q):
                                for pa in range(A):
                                    prev = dp[k][j - 1][pq][pa]
                                    if prev == INF:
                                        continue
                                    new_bn = max(prev, stage, edge)
                                    if new_bn < best:
                                        best = new_bn
                                        best_k, best_pq, best_pa = k, pq, pa
                    if best < INF:
                        dp[i][j][q][a] = best
                        parent[i][j][q][a] = (best_k, best_pq, best_pa)

    # Final: pick best (q, a) at the last stage. `a` at the last stage is
    # unused (no further transfer), so flatten over it.
    best, best_q, best_a = INF, -1, -1
    for q in range(Q):
        for a in range(A):
            if dp[L][N][q][a] < best:
                best, best_q, best_a = dp[L][N][q][a], q, a
    if best_q < 0:
        return None

    layers_per_node: list[int] = []
    quant_per_node: list[Quant] = []
    act_quant_per_edge: list[ActQuant] = []
    i, j, q, a = L, N, best_q, best_a
    while j > 0:
        k, pq, pa = parent[i][j][q][a]
        layers_per_node.append(i - k)
        quant_per_node.append(quants[q])
        if j > 1:
            # Activation quant entering node j = `a` on prev node's state.
            act_quant_per_edge.append(allowed_act_quants[a])
        i, j, q, a = k, j - 1, pq, pa
    layers_per_node.reverse()
    quant_per_node.reverse()
    act_quant_per_edge.reverse()

    weight_ret = sum(l * retention[q] for l, q in zip(layers_per_node, quant_per_node)) / L
    # Activation retention compounds multiplicatively across N-1 boundaries.
    act_ret = 1.0
    for eq in act_quant_per_edge:
        act_ret *= act_retention[eq]
    combined = weight_ret * act_ret
    if combined < accuracy_threshold:
        return None

    return ActQuantPlan(
        layers_per_node=layers_per_node,
        quant_per_node=quant_per_node,
        act_quant_per_edge=act_quant_per_edge,
        bottleneck_latency_s=best,
        weight_accuracy_retention=weight_ret,
        activation_accuracy_retention=act_ret,
        combined_accuracy_retention=combined,
    )
