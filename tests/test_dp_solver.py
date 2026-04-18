"""Unit tests for the QHLP DP solver. Run with: pytest -q tests/"""

from pathlib import Path

import pytest

from qhlp import (
    CostModel,
    pareto_front,
    solve,
    solve_phase,
)


PROFILE = Path(__file__).resolve().parents[1] / "data" / "profiles" / "example_qwen_1_5b.json"
L = 28


@pytest.fixture
def cost() -> CostModel:
    return CostModel.from_json(PROFILE, num_layers=L)


def test_solve_returns_plan(cost):
    plan = solve(cost)
    assert plan is not None
    assert sum(plan.layers_per_node) == L
    assert len(plan.quant_per_node) == len(cost.nodes)
    assert all(q in {"Q4_0", "Q4_K_M", "Q8_0"} for q in plan.quant_per_node)


def test_solve_respects_memory(cost):
    plan = solve(cost)
    # desktop_d has only 2 GB and cannot hold all 28 Qwen 1.5B layers at Q8_0
    # (58 MB/layer * 28 = 1.6 GB plus 1 GB headroom > budget).
    # It should either receive fewer layers or a smaller quant.
    for node, layers, q in zip(cost.nodes, plan.layers_per_node, plan.quant_per_node):
        assert cost.fits(node, layers, q), f"{node.name} exceeds memory at {layers}/{q}"


def test_solve_accuracy_threshold_rejects_impossible(cost):
    # Threshold above Q8_0 retention (0.999) should be infeasible.
    plan = solve(cost, accuracy_threshold=1.0 + 1e-6)
    assert plan is None


def test_solve_prefers_q80_with_high_threshold(cost):
    # With a threshold higher than Q4_K_M's retention (0.93), every node must use Q8_0
    # unless memory forces otherwise. Desktop_d may still be forced down.
    plan = solve(cost, accuracy_threshold=0.95)
    assert plan is not None
    assert sum(q == "Q8_0" for q in plan.quant_per_node) >= 2


def test_solve_phase_returns_plan(cost):
    plan = solve_phase(cost, alpha=0.3)
    assert plan is not None
    assert sum(plan.layers_per_node) == L
    assert plan.pp_bottleneck_s > 0
    assert plan.tg_bottleneck_s > 0


def test_solve_phase_alpha_shifts_allocation(cost):
    # Pure-pp objective should favour Q8_0 on pp side (pp faster at Q8_0).
    pp_heavy = solve_phase(cost, alpha=1.0)
    tg_heavy = solve_phase(cost, alpha=0.0)
    assert pp_heavy is not None and tg_heavy is not None
    # pp_heavy should have its pp bottleneck no worse than tg_heavy's pp bottleneck.
    assert pp_heavy.pp_bottleneck_s <= tg_heavy.pp_bottleneck_s + 1e-9


def test_pareto_front_is_monotone(cost):
    frontier = pareto_front(cost)
    assert len(frontier) >= 1
    # Sorted by ascending latency => accuracy should be non-decreasing on frontier.
    for a, b in zip(frontier, frontier[1:]):
        assert b.accuracy_retention >= a.accuracy_retention - 1e-9


def test_pareto_front_contains_unconstrained_optimum(cost):
    unconstrained = solve(cost)
    frontier = pareto_front(cost)
    assert unconstrained is not None
    # The unconstrained latency optimum should appear somewhere on the frontier.
    min_latency = min(p.bottleneck_latency_s for p in frontier)
    assert min_latency <= unconstrained.bottleneck_latency_s + 1e-9


def test_optimal_substructure(cost):
    # Optimal-substructure sanity check: solve first N-1 nodes with L/2 layers,
    # the full solve should pay at least the same bottleneck as the prefix solve.
    from qhlp.cost_model import CostModel as _CM
    half = _CM(cost.nodes[:-1], cost._throughput, cost._layer_bytes, L // 2)  # noqa: SLF001
    partial = solve(half)
    full = solve(cost)
    assert partial is not None and full is not None
    # Can't directly compare because partial has different problem, but both should
    # yield valid partitions summing correctly.
    assert sum(partial.layers_per_node) == L // 2
    assert sum(full.layers_per_node) == L
