#!/usr/bin/env python3
"""Activation-quant-aware DP sweep on the 4 profiled models at 100 Mbps
and 1 Gbps link speeds. Emits CSV with per-row best (weight_quant_plan,
act_quant_per_edge, bottleneck_latency_ms).

The activation-retention table in activation_quant_dp.py is a
literature order-of-magnitude PLACEHOLDER; communication-cost arithmetic
is exact, but accuracy retention numbers from this script are not
ground truth until that table is replaced with measured perplexity ratios.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qhlp import CostModel  # noqa: E402
from qhlp.activation_quant_dp import solve_with_activation_quant  # noqa: E402

PROFILES = [
    ("Qwen-0.5B", "qwen_0_5b.json", 24, 896),
    ("Llama-3.2-1B", "llama_1b.json", 16, 2048),
    ("Qwen-1.5B", "example_qwen_1_5b.json", 28, 1536),
    ("Llama-3.2-3B", "llama_3b.json", 28, 3072),
]

# activation_elements = hidden_dim * seq_len (batch=1, single-token tg step).
# We use seq_len = 1 for token generation because only the last token's
# hidden state is transferred at each pipeline boundary during decode.
# seq_len=1 captures per-token decode; seq_len=128 captures one chunk of
# prefill — the regime where activation transfers are large enough that
# comm savings from lower-precision activations actually show up.
SEQ_LENS = [1, 128]
LINKS_MBPS = [100.0, 1000.0]


def main() -> None:
    print(
        "model,L,seq_len,link_mbps,act_quant_edges,weight_plan,bottleneck_ms,"
        "weight_ret,act_ret,combined_ret"
    )
    for model, fname, L, hidden in PROFILES:
        cm = CostModel.from_json(ROOT / "data" / "profiles" / fname, num_layers=L)
        N = len(cm.nodes)
        for seq_len in SEQ_LENS:
            act_elements = hidden * seq_len
            for link in LINKS_MBPS:
                links = [link] * (N - 1)
                plan = solve_with_activation_quant(
                    cm, act_elements, link_mbps_between=links
                )
                if plan is None:
                    continue
                print(
                    f"{model},{L},{seq_len},{link:.0f},"
                    f'"{"-".join(plan.act_quant_per_edge)}",'
                    f'"{"/".join(plan.quant_per_node)}",'
                    f"{plan.bottleneck_latency_s*1000:.3f},"
                    f"{plan.weight_accuracy_retention:.4f},"
                    f"{plan.activation_accuracy_retention:.4f},"
                    f"{plan.combined_accuracy_retention:.4f}"
                )


if __name__ == "__main__":
    main()
