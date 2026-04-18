#!/usr/bin/env bash
# Measured perplexity on WikiText-2 for the 4 profiled models
# x 3 quantization levels. 12 runs, ~30-60 minutes each on a 4-core CPU.
#
# Output: appends to data/results/2026-04-19_perplexity.csv.
#
# Dependencies:
#   - llama.cpp built with PERPLEXITY_EXAMPLE=ON (`make llama-perplexity`)
#   - WikiText-2 raw validation split at $WIKITEXT_PATH
#     (e.g. `wiki.test.raw` from
#      https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-raw-v1.zip)
#   - GGUF weights for each (model, quant) at $GGUF_DIR/<model>_<quant>.gguf
#
# Usage:
#   LLAMA_CPP=/path/to/llama.cpp \
#   GGUF_DIR=/path/to/gguf \
#   WIKITEXT_PATH=/path/to/wiki.test.raw \
#   bash scripts/run_perplexity.sh

set -euo pipefail

: "${LLAMA_CPP:?set LLAMA_CPP to your llama.cpp checkout}"
: "${GGUF_DIR:?set GGUF_DIR to the directory with quantized GGUF weights}"
: "${WIKITEXT_PATH:?set WIKITEXT_PATH to wiki.test.raw}"

PERPLEXITY="$LLAMA_CPP/llama-perplexity"
if [[ ! -x "$PERPLEXITY" ]]; then
    echo "llama-perplexity not found at $PERPLEXITY; build it first"
    exit 1
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$HERE/data/results/2026-04-19_perplexity.csv"
echo "model,quant,perplexity,seconds,tokens" > "$OUT"

MODELS=(
    "qwen_0_5b:Qwen-0.5B"
    "llama_1b:Llama-3.2-1B"
    "qwen_1_5b:Qwen-1.5B"
    "llama_3b:Llama-3.2-3B"
)
QUANTS=("Q4_0" "Q4_K_M" "Q8_0")
CTX=512

for pair in "${MODELS[@]}"; do
    slug="${pair%%:*}"
    name="${pair##*:}"
    for q in "${QUANTS[@]}"; do
        gguf="$GGUF_DIR/${slug}_${q}.gguf"
        if [[ ! -f "$gguf" ]]; then
            echo "skip $name $q (missing $gguf)"
            continue
        fi
        echo "=== $name at $q ==="
        t0=$(date +%s)
        out=$(
            "$PERPLEXITY" \
                --model "$gguf" \
                --file "$WIKITEXT_PATH" \
                --ctx-size "$CTX" \
                --threads "$(sysctl -n hw.ncpu 2>/dev/null || nproc)" \
                2>&1 | tail -20
        )
        t1=$(date +%s)
        elapsed=$((t1 - t0))
        # llama-perplexity final line: "Final estimate: PPL = X.XXXX +/- ..."
        ppl=$(echo "$out" | awk '/Final estimate/ {print $5}' | head -1)
        # "tokens over X chunks of Y tokens"
        tokens=$(echo "$out" | awk '/chunks of/ {print $NF * $(NF-4)}' | head -1)
        echo "${name},${q},${ppl:-NA},${elapsed},${tokens:-NA}" >> "$OUT"
    done
done

echo
echo "Perplexity results written to $OUT"
