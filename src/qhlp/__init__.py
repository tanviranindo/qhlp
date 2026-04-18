"""QHLP: Quantization-aware Heterogeneous Layer Partitioning.

Public API:
    solve                       - baseline joint partition + per-node quantization DP
    solve_phase                 - phase-aware extension (pp / tg quantization decoupled)
    solve_with_activation_quant - activation-quantization extension (per-edge)
    pareto_front                - Pareto-frontier reporter over (latency, accuracy)
"""

from qhlp.activation_quant_dp import ActQuantPlan, solve_with_activation_quant
from qhlp.cost_model import CostModel, Node, Quant
from qhlp.dp_solver import Plan, solve
from qhlp.pareto import pareto_front
from qhlp.phase_aware_dp import PhasePlan, solve_phase

__all__ = [
    "solve",
    "solve_phase",
    "solve_with_activation_quant",
    "pareto_front",
    "Plan",
    "PhasePlan",
    "ActQuantPlan",
    "CostModel",
    "Node",
    "Quant",
]
