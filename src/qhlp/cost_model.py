from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


Quant = str  # one of "Q4_0", "Q4_K_M", "Q8_0"


@dataclass(frozen=True)
class Node:
    name: str
    cores: int
    memory_gb: float


@dataclass(frozen=True)
class PhaseThroughput:
    pp_tok_per_s: float
    tg_tok_per_s: float


class CostModel:
    """Per-(node, quant) cost lookup backed by llama-bench profiling JSON.

    Profile JSON schema (per model):
        {
          "layer_bytes": {"Q4_0": 58e6, "Q4_K_M": 72e6, "Q8_0": 116e6},
          "nodes": [
            {"name": "server_a", "cores": 8, "memory_gb": 32.0,
             "throughput": {
                "Q4_0":   {"pp": 180.0, "tg": 38.2},
                "Q4_K_M": {"pp": 155.0, "tg": 36.5},
                "Q8_0":   {"pp": 310.0, "tg": 34.6}
             }},
            ...
          ]
        }
    """

    def __init__(
        self,
        nodes: list[Node],
        throughput: dict[tuple[str, Quant], PhaseThroughput],
        layer_bytes: dict[Quant, float],
        num_layers: int,
    ):
        self.nodes = nodes
        self._throughput = throughput
        self._layer_bytes = layer_bytes
        self.L = num_layers

    @classmethod
    def from_json(cls, path: str | Path, num_layers: int) -> "CostModel":
        data = json.loads(Path(path).read_text())
        nodes = [Node(n["name"], n["cores"], n["memory_gb"]) for n in data["nodes"]]
        throughput: dict[tuple[str, Quant], PhaseThroughput] = {}
        for node in data["nodes"]:
            for q, tp in node["throughput"].items():
                throughput[(node["name"], q)] = PhaseThroughput(tp["pp"], tp["tg"])
        return cls(nodes, throughput, dict(data["layer_bytes"]), num_layers)

    def layer_latency(self, node: Node, q: Quant, phase: str = "tg") -> float:
        """Seconds per layer for `node` at quant `q` in given phase.

        If the full L-layer model runs at T tok/s on this node, one token takes
        1/T seconds, so each layer's share is 1/(T*L) seconds.
        """
        tp = self._throughput[(node.name, q)]
        rate = tp.pp_tok_per_s if phase == "pp" else tp.tg_tok_per_s
        return 1.0 / (rate * self.L)

    def memory_for_layers(self, k: int, q: Quant) -> float:
        """Memory in bytes to hold k layers at quantization q (weights only)."""
        return k * self._layer_bytes[q]

    def fits(self, node: Node, k: int, q: Quant, headroom_gb: float = 1.0) -> bool:
        bytes_needed = self.memory_for_layers(k, q)
        budget = (node.memory_gb - headroom_gb) * 1e9
        return bytes_needed <= budget

    def quants(self) -> Iterable[Quant]:
        return self._layer_bytes.keys()
