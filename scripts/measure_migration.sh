#!/usr/bin/env bash
# Measure GGUF shard-migration latency at 1 Gbps and 100 Mbps.
#
# Uses `tc` qdisc to shape the loopback or a specified interface, then times
# a file transfer of realistic shard sizes (116 MB, 232 MB, 464 MB to simulate
# 1/2/4 transformer layers at Q8_0 for a 3B-class model).
#
# Usage:  sudo scripts/measure_migration.sh <iface> <dest_host>
#   - <iface>: network interface to shape (eth0, en0, lo for local test)
#   - <dest_host>: SSH-reachable host that receives the transfer
#
# Requires: tc (iproute2), ssh, scp, dd, bc

set -euo pipefail

IFACE="${1:?usage: $0 <iface> <dest_host>}"
DEST="${2:?usage: $0 <iface> <dest_host>}"
WORK=/tmp/qhlp-migration

mkdir -p "$WORK"

# Synthetic shard sizes in MB.
SIZES=(116 232 464)
# Link rates in Mbps.
RATES=(100 1000)

clean_tc () {
    tc qdisc del dev "$IFACE" root 2>/dev/null || true
}

shape () {
    local rate_mbit="$1"
    clean_tc
    tc qdisc add dev "$IFACE" root handle 1: htb default 10
    tc class add dev "$IFACE" parent 1: classid 1:10 htb rate "${rate_mbit}mbit" ceil "${rate_mbit}mbit"
}

timed_scp () {
    local size_mb="$1"
    local src="$WORK/shard_${size_mb}MB.bin"
    dd if=/dev/urandom of="$src" bs=1M count="$size_mb" status=none
    local start end
    start=$(python3 -c "import time; print(time.monotonic())")
    scp -q "$src" "${DEST}:/tmp/qhlp-recv-${size_mb}MB.bin"
    end=$(python3 -c "import time; print(time.monotonic())")
    python3 -c "print(f'{($end - $start):.4f}')"
    ssh "$DEST" "rm -f /tmp/qhlp-recv-${size_mb}MB.bin" || true
}

echo "rate_mbit,size_mb,seconds,effective_mbit"
for rate in "${RATES[@]}"; do
    shape "$rate"
    # Warmup so the shaper stabilises.
    timed_scp 16 > /dev/null
    for size in "${SIZES[@]}"; do
        sec=$(timed_scp "$size")
        eff=$(python3 -c "print(f'{($size * 8) / $sec:.2f}')")
        echo "${rate},${size},${sec},${eff}"
    done
done

clean_tc
rm -rf "$WORK"
