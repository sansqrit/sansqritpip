"""CMP-100 and V2-086: planned traffic, MPI ranks and the worker backends."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sansqrit.cluster_a43 import plan_distribution, run_mpi, run_tasks
from sansqrit.distributed_a42 import ShardedRun
from sansqrit.errors import ValidationError
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.parameters import Parameter


def mpiexec():
    here = Path(sys.prefix)
    for p in (here / "Library" / "bin" / "mpiexec.exe", here / "bin" / "mpiexec"):
        if p.exists():
            return str(p)
    return shutil.which("mpiexec")


def under_mpi(ranks, *args):
    pytest.importorskip("mpi4py")
    launcher = mpiexec()
    if not launcher:
        pytest.skip("no mpiexec")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p), "OMPI_MCA_rmaps_base_oversubscribe": "1",
           "PRTE_MCA_rmaps_default_mapping_policy": ":oversubscribe", "UCX_TLS": os.environ.get("UCX_TLS", "tcp,sm,self"),
           "PATH": str(Path(launcher).parent) + os.pathsep + os.environ.get("PATH", "")}
    done = subprocess.run([launcher, "-n", str(ranks), sys.executable, *args], capture_output=True, text=True, timeout=300, env=env)
    assert done.returncode == 0, done.stdout + done.stderr
    return json.loads(done.stdout.strip().splitlines()[-1])


def circuit():
    c = CircuitIR(6).h(0).cx(0, 5).rz(0.3, 5).ccx(0, 5, 2).h(4).cz(4, 5)
    c.global_phase = 0.2
    return c


@pytest.mark.parametrize("workers", (1, 2, 4))
def test_the_plan_matches_the_measured_traffic(workers):
    plan = plan_distribution(circuit(), workers)
    with ShardedRun(circuit(), workers=workers) as run:
        run.run()
    assert run.bytes_exchanged == plan["bytes_total"]
    assert plan["shard_bytes"] == 16 * 64 // workers and plan["peak_array_bytes_per_rank"] >= 2 * plan["shard_bytes"]
    with pytest.raises(ValidationError):
        plan_distribution(circuit(), 3)


@pytest.mark.parametrize("ranks", (2, 4))
def test_mpi_ranks_match_the_single_process_and_the_plan(ranks):
    out = under_mpi(ranks, "-m", "sansqrit.cluster_a43", "state", "9")
    assert out["ranks"] == ranks and out["difference"] < 1e-9
    assert max(out["peak_traced_bytes_per_rank"]) <= out["planned_peak"] * 1.2 + 200_000


def test_mpi_worker_pool():
    out = under_mpi(3, "-m", "mpi4py.futures", "-m", "sansqrit.cluster_a43", "tasks")
    assert out["same"] and out["bytes_from_workers"] > 0


def tasks():
    theta = Parameter("t")
    swept = CircuitIR(4).h(0).ry(theta, 1).cx(0, 2).cx(1, 3)
    return [{"circuit": swept.to_dict(), "rows": [{"t": 0.1}, {"t": 0.7}]},
            {"circuit": CircuitIR(60).h(0).cx(0, 59).rz(0.5, 59).h(30).to_dict(), "sparse": True}]


def test_serial_tasks_are_right():
    out = run_tasks("serial", tasks())
    reference = CircuitIR(4).h(0).ry(0.7, 1).cx(0, 2).cx(1, 3).statevector()
    assert np.allclose(out["results"][0][1], reference)
    sparse = dict(out["results"][1][0])
    assert set(sparse) == {0, (1 << 30), 1 | (1 << 59), 1 | (1 << 59) | (1 << 30)}
    assert sum(abs(v) ** 2 for v in sparse.values()) == pytest.approx(1)


@pytest.mark.parametrize("backend", ("dask", "ray"))
def test_dask_and_ray_give_the_serial_result(backend):
    pytest.importorskip("distributed" if backend == "dask" else "ray")
    a, b = run_tasks("serial", tasks()), run_tasks(backend, tasks(), workers=2)
    assert all(np.allclose(x, y) for x, y in zip(a["results"][0], b["results"][0])) and a["results"][1] == b["results"][1]
    assert b["bytes_to_workers"] > 0 and b["bytes_from_workers"] > 0


def test_wrong_backend_and_limits():
    for args, kwargs in ((("spark", tasks()), {}), (("serial", []), {}), (("serial", tasks()), {"workers": 0})):
        with pytest.raises(ValidationError):
            run_tasks(*args, **kwargs)
    assert run_mpi.__doc__
