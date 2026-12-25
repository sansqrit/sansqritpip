"""A state vector over MPI ranks with a plan of its traffic, and the same work sent to Dask, Ray or MPI workers
(CMP-100, V2-086).

    plan_distribution(circuit, ranks=4)           # bytes each rank will send and its largest array memory, before running
    out = run_mpi(circuit)                        # inside "mpiexec -n 4 python ...": rank 0 gets the state and the counts
    run_tasks("dask", tasks, workers=2)           # backends: serial, dask, ray, mpi

    mpiexec -n 4 python -m sansqrit.cluster_a43 state 10     # self-check on a random circuit
    mpiexec -n 3 python -m mpi4py.futures -m sansqrit.cluster_a43 tasks

The traffic numbers count amplitude data between ranks during gates; the final collection on rank 0 is counted separately.
Run on one computer here. No result about several computers or about speed follows from it.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from typing import Any, Sequence

import numpy as np

from .distributed_a42 import ShardedRun, _apply
from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from .quantum.circuit_ir import CircuitIR

__all__ = ["plan_distribution", "run_mpi", "run_tasks", "simulate_task"]


def _schedule(circuit, ranks: int) -> tuple[ShardedRun, list[tuple[list[tuple[int, int]], np.ndarray, list[int]]]]:
    run = ShardedRun(circuit, workers=ranks)  # only its checks and gate list are used; no process is started
    steps = []
    for matrix, qubits in run.gates:
        free = [q for q in range(run.local) if q not in qubits]
        swaps, local = [], []
        for q in qubits:
            if q >= run.local:
                low = free.pop()
                swaps.append((q - run.local, low))
                q = low
            local.append(q)
        steps.append((swaps, matrix, local))
    return run, steps


def plan_distribution(circuit, ranks: int) -> dict[str, Any]:
    """What running the circuit on ``ranks`` (1, 2, 4 or 8) will cost in traffic and array memory, without running it."""
    run, steps = _schedule(circuit, ranks)
    shard = 16 << run.local
    exchanges = sum(2 * len(swaps) for swaps, _, _ in steps)  # out and back for every global qubit of a gate
    return {"qubits": run.n, "ranks": ranks, "local_qubits": run.local, "gates": len(steps), "exchanges": exchanges,
            "bytes_sent_per_rank": exchanges * shard // 2, "bytes_total": exchanges * shard // 2 * ranks,
            "shard_bytes": shard, "peak_array_bytes_per_rank": shard * 2 + (shard if exchanges else 0),
            "gather_bytes": shard * (ranks - 1)}


def run_mpi(circuit, comm: Any = None) -> dict[str, Any] | None:
    """Run on the ranks of an MPI communicator. Rank 0 returns the state and measured traffic, the others return ``None``."""
    if comm is None:
        try:
            from mpi4py import MPI
        except (ImportError, RuntimeError):
            raise FeatureNotAvailableError("this needs mpi4py and an MPI library") from None
        comm = MPI.COMM_WORLD
    ranks, rank = comm.Get_size(), comm.Get_rank()
    import tracemalloc
    run, steps = _schedule(circuit, ranks)
    tracemalloc.start()
    shard = np.zeros(1 << run.local, dtype=complex)
    if rank == 0:
        shard[0] = 1
    index = np.arange(shard.size, dtype=np.int32)
    base = tracemalloc.get_traced_memory()[0] - shard.nbytes
    sent = 0

    def exchange(high: int, low: int) -> None:
        nonlocal sent
        mine = rank >> high & 1
        choose = (index >> low) & 1 != mine  # the half that belongs to the partner
        out = shard[choose]
        back = np.empty_like(out)
        comm.Sendrecv(out, dest=rank ^ (1 << high), recvbuf=back, source=rank ^ (1 << high))
        shard[choose] = back
        sent += out.nbytes

    for swaps, matrix, local in steps:
        for high, low in swaps:
            exchange(high, low)
        shard = _apply(shard, matrix, local)
        for high, low in reversed(swaps):
            exchange(high, low)
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    counts = comm.gather((sent, peak), root=0)
    parts = comm.gather(np.ascontiguousarray(shard), root=0)
    if rank:
        return None
    return {"state": np.concatenate(parts) * run.phase, "ranks": ranks, "bytes_sent_per_rank": [c[0] for c in counts],
            "peak_traced_bytes_per_rank": [c[1] for c in counts]}


def simulate_task(task: dict[str, Any]) -> list[Any]:
    """One unit of work: the states (or, for sparse circuits, the nonzero amplitudes) of a circuit at several parameter rows."""
    circuit = CircuitIR.from_dict(task["circuit"])
    out = []
    for row in task.get("rows") or [{}]:
        bound = circuit.bind(row) if row else circuit
        if task.get("sparse"):
            state = {0: 1 + 0j}
            for op in bound:
                matrix = CircuitIR(len(op.qubits)).append(op.name, range(len(op.qubits)), op.numeric_params(), matrix=op.matrix).unitary_matrix()
                new: dict[int, complex] = {}
                mask = sum(1 << q for q in op.qubits)
                for basis, amplitude in state.items():
                    column = sum((basis >> q & 1) << k for k, q in enumerate(op.qubits))
                    for r in np.flatnonzero(np.abs(matrix[:, column]) > 1e-15):
                        target = (basis & ~mask) | sum((int(r) >> k & 1) << q for k, q in enumerate(op.qubits))
                        new[target] = new.get(target, 0) + amplitude * matrix[r, column]
                state = {k: v for k, v in new.items() if abs(v) > 1e-15}
                if len(state) > 1 << 16:
                    raise ResourceLimitExceeded("the state is not sparse")
            out.append(sorted((k, complex(v)) for k, v in state.items()))
        else:
            out.append(bound.statevector())
    return out


def run_tasks(backend: str, tasks: Sequence[dict[str, Any]], *, workers: int = 2) -> dict[str, Any]:
    """Run ``simulate_task`` for every task on the chosen backend. Reports the time and the pickled size of what moves."""
    tasks = list(tasks)
    if backend not in ("serial", "dask", "ray", "mpi"):
        raise ValidationError("the backends are serial, dask, ray and mpi")
    if not tasks or len(tasks) > 1000 or type(workers) is not int or not 1 <= workers <= 8:
        raise ValidationError("1 to 1000 tasks and 1 to 8 workers")
    start = time.perf_counter()
    try:
        if backend == "serial":
            results = [simulate_task(t) for t in tasks]
        elif backend == "dask":
            from distributed import Client, LocalCluster
            with LocalCluster(n_workers=workers, threads_per_worker=1, processes=True, dashboard_address=None) as cluster, Client(cluster) as client:
                results = client.gather(client.map(simulate_task, tasks, pure=False))
        elif backend == "ray":
            os.environ.setdefault("RAY_USAGE_STATS_ENABLED", "0")  # no usage report to the makers of Ray
            import ray
            started = not ray.is_initialized()
            if started:
                ray.init(num_cpus=workers, include_dashboard=False, log_to_driver=False)
            try:
                remote = ray.remote(simulate_task)
                results = ray.get([remote.remote(t) for t in tasks])
            finally:
                if started:
                    ray.shutdown()
        else:
            from mpi4py.futures import MPIPoolExecutor
            with MPIPoolExecutor() as pool:
                results = list(pool.map(simulate_task, tasks))
    except ImportError as e:
        raise FeatureNotAvailableError(f"the backend {backend} is not installed: {e}") from None
    return {"backend": backend, "results": results, "seconds": time.perf_counter() - start,
            "bytes_to_workers": sum(len(pickle.dumps(t)) for t in tasks), "bytes_from_workers": sum(len(pickle.dumps(r)) for r in results)}


def _demo_circuit(qubits: int) -> CircuitIR:
    rng = np.random.default_rng(1)
    c = CircuitIR(qubits)
    for _ in range(4 * qubits):
        a, b = (int(x) for x in rng.choice(qubits, 2, replace=False))
        c.h(a).cx(a, b).rz(float(rng.uniform()), b)
    return c


def main(argv: list[str]) -> int:
    if argv[:1] == ["state"]:
        circuit = _demo_circuit(int(argv[1]) if len(argv) > 1 else 10)
        out = run_mpi(circuit)
        if out is None:
            return 0
        plan = plan_distribution(circuit, out["ranks"])
        error = float(np.abs(out["state"] - circuit.statevector()).max())
        if error > 1e-9 or set(out["bytes_sent_per_rank"]) != {plan["bytes_sent_per_rank"]}:
            raise VerificationError("the distributed run differs from the single process or from the plan")
        print(json.dumps({"ranks": out["ranks"], "difference": error, "bytes_sent_per_rank": out["bytes_sent_per_rank"],
                          "peak_traced_bytes_per_rank": out["peak_traced_bytes_per_rank"], "planned_peak": plan["peak_array_bytes_per_rank"]}))
        return 0
    if argv[:1] == ["tasks"]:
        circuit = _demo_circuit(6)
        tasks = [{"circuit": circuit.to_dict()}, {"circuit": CircuitIR(40).h(0).cx(0, 39).to_dict(), "sparse": True}]
        a, b = run_tasks("serial", tasks), run_tasks("mpi", tasks)
        same = np.allclose(a["results"][0][0], b["results"][0][0]) and a["results"][1] == b["results"][1]
        print(json.dumps({"backend": "mpi", "same": bool(same), "bytes_to_workers": b["bytes_to_workers"], "bytes_from_workers": b["bytes_from_workers"]}))
        return 0 if same else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
