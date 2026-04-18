#!/usr/bin/env python3
"""macOS/Linux-agnostic GGUF migration-time measurement.

Uses a token-bucket rate limiter over localhost TCP sockets. Works
without `tc` or superuser. Results are plausible lower bounds; a real
two-host run will be slightly slower due to NIC + driver overhead.
Outputs CSV to stdout with the same schema as measure_migration.sh.

Usage:
    python3 scripts/measure_migration_local.py [--rates 100,1000] [--sizes 116,232,464]
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
from dataclasses import dataclass


CHUNK = 64 * 1024  # 64 KB transmit chunks


@dataclass
class Measurement:
    rate_mbit: int
    size_mb: int
    seconds: float

    @property
    def effective_mbit(self) -> float:
        return (self.size_mb * 8) / self.seconds if self.seconds > 0 else 0.0


def _server(port: int, total_bytes: int, ready: threading.Event) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    ready.set()
    conn, _ = srv.accept()
    received = 0
    while received < total_bytes:
        data = conn.recv(CHUNK)
        if not data:
            break
        received += len(data)
    conn.close()
    srv.close()


def _send_with_rate(port: int, total_bytes: int, rate_mbit: int) -> float:
    """Token-bucket limited send from localhost producer to localhost consumer."""
    bytes_per_sec = (rate_mbit * 1_000_000) / 8
    bucket = bytes_per_sec
    last = time.monotonic()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect(("127.0.0.1", port))
    sent = 0
    t0 = time.perf_counter()
    while sent < total_bytes:
        now = time.monotonic()
        bucket += (now - last) * bytes_per_sec
        if bucket > bytes_per_sec:
            bucket = bytes_per_sec
        last = now
        if bucket < 1024:
            time.sleep(0.0005)
            continue
        take = int(min(CHUNK, bucket, total_bytes - sent))
        payload = b"\x00" * take
        sock.sendall(payload)
        bucket -= take
        sent += take
    t1 = time.perf_counter()
    sock.close()
    return t1 - t0


def measure(size_mb: int, rate_mbit: int, port: int = 52100) -> Measurement:
    total = size_mb * 1024 * 1024
    ready = threading.Event()
    thread = threading.Thread(target=_server, args=(port, total, ready), daemon=True)
    thread.start()
    ready.wait()
    elapsed = _send_with_rate(port, total, rate_mbit)
    thread.join(timeout=5.0)
    return Measurement(rate_mbit, size_mb, elapsed)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rates", default="100,1000", help="comma-separated Mbps")
    parser.add_argument("--sizes", default="116,232,464", help="comma-separated MB")
    parser.add_argument("--warmup", type=int, default=16, help="warmup transfer MB")
    args = parser.parse_args()

    rates = [int(x) for x in args.rates.split(",")]
    sizes = [int(x) for x in args.sizes.split(",")]

    print("rate_mbit,size_mb,seconds,effective_mbit")
    base_port = 52100
    for i, rate in enumerate(rates):
        measure(args.warmup, rate, port=base_port + i * 100)  # warmup
        for j, size in enumerate(sizes):
            m = measure(size, rate, port=base_port + i * 100 + j + 1)
            print(f"{m.rate_mbit},{m.size_mb},{m.seconds:.4f},{m.effective_mbit:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
