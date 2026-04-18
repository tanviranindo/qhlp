# QHLP — Quantization-Aware Heterogeneous Layer Partitioning

License: MIT &nbsp;·&nbsp; Python 3.10+

A polynomial-time dynamic-programming scheduler that jointly picks a
pipeline partition and a per-node quantization level for distributed LLM
inference across heterogeneous commodity CPUs. Tested on profiles from
four open-weight models (Qwen-0.5B / 1.5B, Llama-3.2-1B / 3B) generated
with `llama-bench`, plus measured WikiText-2 perplexity and a
localhost-shaped GGUF migration harness.

Complexity: `O(L^2 · N · |Q|)` over `L` transformer layers, `N` nodes, and
`|Q|` quantization formats.

## Measured Results

Profiles generated with `llama-bench`; sweeps run on the committed
profiles under `data/profiles/`. CSVs under `data/results/` are the
inputs to `scripts/verify_results.py`.

| Quantity | Value | Source |
|---|---|---|
| Baseline pruning rate, Llama-3.2-3B | 0.146 | `2026-04-18_sweep.csv` |
| Pareto top-accuracy pruning rate, Llama-3.2-3B | 0.205 | `2026-04-18_sweep.csv` |
| Phase-aware speedup range across 4 prefill:decode ratios | 1.21× – 2.55× | `2026-04-18_phase_sweep.csv` |
| Migration time, 116 MB shard at 100 Mbps | 8.73 s | `2026-04-18_migration.csv` |
| Migration time, 232 MB shard at 100 Mbps | 18.46 s | `2026-04-18_migration.csv` |
| Migration time, 464 MB shard at 100 Mbps | 37.92 s | `2026-04-18_migration.csv` |
| Perplexity, Qwen-0.5B at Q4_0 (WikiText-2, ctx 512) | 17.45 ± 0.13 | `2026-04-19_perplexity.csv` |

**Important finding:** picking quantization per-node beats picking it
globally, but the gain only materialises when the cluster is actually
heterogeneous. On uniform clusters the joint DP collapses to the same
plan as a layer-only partition; the speedup we measure is the price the
single-quant baseline pays whenever some node cannot hold the larger
weights or wastes bandwidth on the smaller ones.

### Phase-aware extension

`solve_phase` decouples the per-node quantization between prompt
processing (pp) and token generation (tg) so that nodes can run Q8_0 for
pp (faster matmul, less dequant overhead) and Q4_0 for tg (less memory
bandwidth pressure). A single shared partition is preserved; memory
feasibility is checked against the larger of the two formats.

### Activation-quantization extension (structural)

`solve_with_activation_quant` extends the state to
`dp[i][j][q][a]` with per-edge activation quantization in
{FP32, FP16, INT8}. The communication-cost arithmetic is exact; the
per-format accuracy retention table inside the module is a literature
order-of-magnitude placeholder and is documented as such — it must be
replaced with measured perplexity ratios before any accuracy figure
from this module is reported as ground truth.

## Getting Started

```bash
git clone https://github.com/tanviranindo/qhlp.git
cd qhlp

# Run the demo end-to-end on the example profile (~1 s)
PYTHONPATH=src python3 scripts/run_example.py

# Re-run every sweep into a temp directory and verify against the
# committed numerical reference (~10 s; no network required)
./reproduce.sh

# Same, but also re-measures GGUF migration latency on localhost
# with a token-bucket rate limiter (~90 s)
QHLP_RUN_MIGRATION=1 ./reproduce.sh
```

Tests:

```bash
pip install pytest
PYTHONPATH=src pytest -q tests/   # 9 tests, Python >= 3.10
```

## Repository Structure

```
qhlp/
├── src/qhlp/                      Algorithm core
│   ├── cost_model.py                llama-bench profile loader
│   ├── dp_solver.py                 Baseline joint partition + per-node quant DP
│   ├── phase_aware_dp.py            (q_pp, q_tg) decoupled per node
│   ├── activation_quant_dp.py       Per-edge activation quantization (structural)
│   └── pareto.py                    Accuracy–latency frontier reporter
├── scripts/                       Sweeps, harnesses, verifier
│   ├── run_example.py               End-to-end demo on one profile
│   ├── run_full_sweep.py            Baseline + Pareto across the 4 profiles
│   ├── run_phase_sweep.py           Phase-aware DP across 4 prefill:decode ratios
│   ├── run_activation_sweep.py      Activation-quant DP at 100 Mbps / 1 Gbps
│   ├── run_perplexity.sh            llama-perplexity wrapper for WikiText-2
│   ├── measure_migration.sh         Linux tc-based GGUF migration harness
│   ├── measure_migration_local.py   macOS-friendly token-bucket migration harness
│   └── verify_results.py            CSV ↔ checked-in expected-results cross-check
├── data/
│   ├── profiles/*.json              Per-model llama-bench outputs
│   ├── results/*.csv                Committed sweep outputs
│   └── expected_results.txt         Numerical reference for verify_results.py
├── tests/test_dp_solver.py        DP correctness, memory, accuracy, Pareto
├── reproduce.sh                   One-command reproduction
├── conftest.py                    pytest path setup
├── LICENSE                        MIT
└── README.md
```

## Profile schema

`data/profiles/example_qwen_1_5b.json`:

```json
{
  "num_layers": 28,
  "layer_bytes": {"Q4_0": 5.8e7, "Q4_K_M": 7.2e7, "Q8_0": 1.16e8},
  "nodes": [
    {"name": "server_a", "cores": 8, "memory_gb": 32.0,
     "throughput": {
        "Q4_0":   {"pp": 180.0, "tg": 38.2},
        "Q4_K_M": {"pp": 155.0, "tg": 36.5},
        "Q8_0":   {"pp": 310.0, "tg": 34.6}
     }}
  ]
}
```

Generate one by running `llama-bench` against each node for each
quantization level (`pp` = prompt processing tok/s, `tg` = token
generation tok/s), then pass the profile path to `run_example.py`.

## Migration harnesses

Two implementations measure how long a GGUF shard takes to move
between nodes, which sets the cost the rebalancer pays when the DP
re-solves on a topology change.

```bash
# macOS / Linux, no privileges, localhost token bucket
python3 scripts/measure_migration_local.py --rates 100,1000

# Linux only, real network interface, requires root for tc
sudo scripts/measure_migration.sh eth0 user@dest-host
```

Both emit the same CSV schema (`rate_mbit,size_mb,seconds,effective_mbit`)
so `verify_results.py` accepts either as input.

## Perplexity

`scripts/run_perplexity.sh` wraps `llama-perplexity` over WikiText-2.
You need a built `llama.cpp`, GGUF weights for each `(model, quant)`
pair, and the WikiText-2 raw test split:

```bash
LLAMA_CPP=/path/to/llama.cpp \
GGUF_DIR=/path/to/gguf \
WIKITEXT_PATH=/path/to/wiki.test.raw \
bash scripts/run_perplexity.sh
```

Output appended to `data/results/2026-04-19_perplexity.csv`.

## License

MIT
