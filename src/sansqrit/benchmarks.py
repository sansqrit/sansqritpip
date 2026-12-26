"""Reproducible local benchmark harness (V2-167). Reports timings with the machine and versions;
no speed ratio is claimed without the conditions next to it."""
from __future__ import annotations

import statistics
import time
from typing import Any, Callable

from .contracts import environment_versions, utcnow


def time_call(fn: Callable[[], Any], *, repeat: int = 5, warmup: int = 1) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return {"median_s": statistics.median(times), "min_s": min(times), "max_s": max(times), "repeat": repeat}


def run_suite(*, repeat: int = 3) -> dict[str, Any]:
    """Small standard suite: dense statevector QFT, HiGHS knapsack, VQE H2, routing (8 customers)."""
    import numpy as np
    from .quantum import h2_hamiltonian_sto3g, qft_circuit, vqe, hardware_efficient_ansatz
    from .registry import run
    rng = np.random.default_rng(1)
    pts = rng.uniform(0, 10, (9, 2)).tolist()
    cases = {
        "statevector_qft_14q": lambda: qft_circuit(14).statevector(),
        "knapsack_30_items_highs": lambda: run("optimization.knapsack", values=list(rng.integers(1, 20, 30)),
                                               weights=list(rng.integers(1, 10, 30)), capacity=60),
        "vqe_h2_hardware_efficient": lambda: vqe(h2_hamiltonian_sto3g(), hardware_efficient_ansatz(2, 1)),
        "vrp_8_customers_heuristic": lambda: run("logistics.vehicle_routing", locations=pts, demands=[0] + [1] * 8,
                                                 vehicles=[4, 4, 4], solver="heuristic-savings"),
    }
    return {"created_at": utcnow(), "versions": environment_versions(),
            "results": {k: time_call(v, repeat=repeat) for k, v in cases.items()}}
