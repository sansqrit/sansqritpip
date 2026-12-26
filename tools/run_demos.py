"""Write the starter notebooks and run every demo from a clean start.

    python tools/run_demos.py --write      write examples/v2/notebooks/*.ipynb from the texts below
    python tools/run_demos.py              run all notebooks (Jupyter kernel) and all examples/v2/*.py scripts
    python tools/run_demos.py --check      only compare the notebook files with the texts below

Every demo runs in a new process or kernel and an empty folder, with the installed ``sansqrit``. A notebook fails if a cell
raises, or if its output does not say how the result was computed ("executed:") and what it is compared with ("baseline:").
Known answers are asserted inside the notebooks. Needs ``pip install sansqrit[notebook,ortools,data]``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "examples/v2/notebooks"

PN16 = """NAME : P-n16-k8
COMMENT : (Augerat et al, No of trucks: 8, Optimal value: 450)
TYPE : CVRP
DIMENSION : 16
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 35
NODE_COORD_SECTION
1 30 40
2 37 52
3 49 49
4 52 64
5 31 62
6 52 33
7 42 41
8 52 41
9 57 58
10 62 42
11 42 57
12 27 68
13 43 67
14 58 48
15 58 27
16 37 69
DEMAND_SECTION
1 0
2 19
3 30
4 16
5 23
6 11
7 31
8 15
9 28
10 8
11 8
12 7
13 14
14 6
15 19
16 11
DEPOT_SECTION
1
-1
EOF
"""
FT06 = """6 6
2 1 0 3 1 6 3 7 5 3 4 6
1 8 2 5 4 10 5 10 0 10 3 4
2 5 3 4 5 8 0 9 1 1 4 7
1 5 0 5 2 5 3 3 4 8 5 9
2 9 1 3 4 5 5 4 0 3 3 1
1 3 3 3 5 9 0 10 4 4 2 1
"""

NOTEBOOKS = {
    "01_delivery_routes": [
        "# Delivery routes\nA public benchmark with 15 customers and trucks that carry 35 units. The published optimum is 450 "
        "([CVRPLIB](https://galgos.inf.puc-rio.br/cvrplib/), instance P-n16-k8). The solver is classical.",
        "from pathlib import Path\nimport sansqrit as sq\n\nPath('P-n16-k8.vrp').write_text('''" + PN16 + "''')\ninstance = sq.load_instance('P-n16-k8.vrp')\nprint(instance.constraints())",
        "result = instance.solve(time_limit=3)\nprint(result.summary())\nassert result.feasible and result.objective == 450",
        "for route in result.solution['routes']:\n    print(route['stops'], 'load', route['load'], 'distance', route['distance'])",
        "## Your own data\nGive coordinates, demands and vehicles directly, or an Excel file with sheets `orders` and `fleet`.",
        "mine = sq.run('logistics.vehicle_routing', locations=[(0, 0), (2, 6), (5, 1), (6, 5), (8, 2)], demands=[0, 2, 3, 1, 2], vehicles=[5, 5], time_limit=1)\nprint(mine.summary())"],
    "02_job_shop_schedule": [
        "# Job-shop schedule\nSix jobs on six machines, the instance ft06 of the "
        "[OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/jobshopinfo.html). Its shortest schedule takes 55 time units. The solver is classical.",
        "import sansqrit as sq\nfrom sansqrit.instances_a23 import parse_jobshop\n\njobs = parse_jobshop('''" + FT06 + "''')\nresult = jobs.solve()\nprint(result.summary())\nassert result.solution['makespan'] == 55",
        "for machine, tasks in sorted(result.solution['gantt'].items()):\n    print('machine', machine, tasks)"],
    "03_staff_roster": [
        "# Staff roster\nCover three shifts for a week with five people. Preferences and names are made up. The solver is classical.",
        "import sansqrit as sq\n\nresult = sq.functions.staff_rostering(staff=['Asha', 'Ben', 'Chen', 'Dara', 'Eli'], days=7, shifts=['morning', 'evening', 'night'],\n"
        "    demand={'morning': 2, 'evening': 1, 'night': 1}, unavailable=[('Asha', 'd6'), ('Ben', 'd7')], max_shifts=6)\nprint(result.summary())\nassert result.feasible",
        "for person, week in result.solution['roster'].items():\n    print(person, week)"],
    "04_power_dispatch": [
        "# Power dispatch\nA three-bus network with one line limit. The solver is classical; the numbers can be checked by hand.",
        "import sansqrit as sq\n\nresult = sq.functions.optimal_power_flow(buses=['north', 'city', 'south'],\n    lines=[('north', 'city', 0.1, 60), ('city', 'south', 0.1, 100), ('north', 'south', 0.1, 100)],\n"
        "    generators=[{'name': 'hydro', 'bus': 'north', 'pmax': 200, 'cost': 10}, {'name': 'gas', 'bus': 'south', 'pmax': 200, 'cost': 30}],\n    loads={'city': 150})\nprint(result.summary())\nprint(result.solution['dispatch'])",
        "Two thirds of the hydro power and one third of the gas power flow over the line north-city, which may carry 60. "
        "With `hydro + gas = 150` this gives `hydro = 30` and `gas = 120`.",
        "dispatch = result.solution['dispatch']\nassert abs(dispatch['hydro'] - 30) < 1e-6 and abs(dispatch['gas'] - 120) < 1e-6"],
    "05_portfolio": [
        "# Portfolio model\nMean and covariance are made-up numbers. This shows how the model works; it is not investment advice.",
        "import numpy as np\nimport sansqrit as sq\n\nrng = np.random.default_rng(0)\nA = rng.normal(size=(5, 5)) * 0.1\ncovariance = (A @ A.T + np.diag([0.02, 0.05, 0.03, 0.01, 0.08])).tolist()\n"
        "result = sq.functions.portfolio_allocation(expected_returns=[0.08, 0.12, 0.10, 0.07, 0.15], covariance=covariance, risk_aversion=3, assets=list('abcde'))\n"
        "print(result.summary())\nprint(result.solution['weights'])\nassert abs(sum(result.solution['weights'].values()) - 1) < 1e-6"],
    "06_ground_state_energy": [
        "# Ground state of a small molecule\nThe variational algorithm (VQE) runs on a simulator and is compared with exact diagonalisation of the same two-qubit model of hydrogen.",
        "from sansqrit.quantum import h2_hamiltonian_sto3g, hardware_efficient_ansatz, vqe\n\nresult = vqe(h2_hamiltonian_sto3g(), hardware_efficient_ansatz(2, 1))\n"
        "print('executed: exact statevector simulation, no quantum hardware')\nprint('VQE energy', result.energy, 'after', result.evaluations, 'evaluations')\nprint('baseline: exact diagonalisation', result.exact_energy)\nassert abs(result.energy - result.exact_energy) < 1e-6"],
    "07_search_and_max_cut": [
        "# Search and max-cut\nGrover search is compared with its theory, and QAOA with the exact optimum. Both run on a simulator. For problems this small a classical search is faster.",
        "import math\nfrom sansqrit.quantum import grover_circuit\n\ncircuit = grover_circuit(4, [11], iterations=3)\nfound = circuit.probabilities()['1011']\ntheory = math.sin(7 * math.asin(1 / 4)) ** 2\n"
        "print('executed: exact statevector simulation, no quantum hardware')\nprint('success probability', found)\nprint('baseline: theory', theory)\nassert abs(found - theory) < 1e-9",
        "import sansqrit as sq\n\nring = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]\nresult = sq.run('optimization.maxcut', edges=ring, compare_quantum=True, seed=1)\nprint(result.summary())\nprint('quantum:', result.quantum['verdict'])\nassert result.objective == 4"],
    "08_interactive_circuit": [
        "# Interactive circuit\nMove a slider: the circuit is bound to the new angle and simulated again. The view refuses circuits above its size limit.",
        "import math\nimport sansqrit as sq\nfrom sansqrit.quantum import Parameter, PauliSum\n\ntheta = Parameter('theta')\ncircuit = sq.CircuitIR(2).ry(theta, 0).cx(0, 1)\n"
        "view = sq.explore(circuit, {'theta': (0.0, math.pi, 0.4)}, observable=PauliSum(2, {'ZI': 1.0}), shots=1000)\nview.widget",
        "view.inputs['theta'].value = 1.2      # the same as moving the slider\nangle = view.values['theta']\nprint('executed:', view.result['type'])\nprint('expectation value', view.result['expectation'])\n"
        "print('baseline: cos(theta) =', math.cos(angle))\nassert view.runs == 2 and abs(view.result['expectation'] - math.cos(angle)) < 1e-9",
        "layers = sq.explore(lambda qubits: sq.CircuitIR(qubits).h(0), {'qubits': (1, 16, 2)}, max_qubits=10)\nlayers.widget\nlayers.inputs['qubits'].value = 16\nprint(layers.message)\nassert layers.result is None and 'at most 10' in layers.message"],
}


def notebook(name: str, texts: list[str]) -> str:
    cells = []
    for k, text in enumerate(texts):
        words = text.startswith(("# ", "## ")) or text.startswith("Two thirds")
        cell = {"cell_type": "markdown" if words else "code", "id": f"{name[:2]}-{k}", "metadata": {}, "source": text.splitlines(True)}
        if not words:
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
    return json.dumps({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}, indent=1) + "\n"


def stale() -> list[str]:
    have = {p.stem for p in FOLDER.glob("*.ipynb")}
    return sorted((have ^ set(NOTEBOOKS)) | {n for n in have & set(NOTEBOOKS) if (FOLDER / f"{n}.ipynb").read_text(encoding="utf-8") != notebook(n, NOTEBOOKS[n])})


def run_notebook(path: Path) -> str | None:
    """Execute a notebook in a new kernel; returns a problem or None."""
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        try:
            NotebookClient(book, timeout=300, resources={"metadata": {"path": work}}).execute()
        except CellExecutionError as error:
            return str(error)[-600:]
    text = "".join(o.get("text", "") for c in book.cells if c.cell_type == "code" for o in c.outputs)
    lines = [line.strip() for line in text.splitlines()]
    missing = [w for w in ("executed:", "baseline:") if not any(line.startswith(w) for line in lines)]
    return f"no {' and no '.join(missing)} line in the output" if missing else None


def run_script(path: Path) -> str | None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        env = {**os.environ, "SANSQRIT_WORKSPACE": work, "SANSQRIT_HOME": str(Path(work) / "home"), "PYTHONIOENCODING": "utf-8"}
        r = subprocess.run([sys.executable, str(path)], cwd=work, env=env, capture_output=True, text=True, encoding="utf-8", timeout=600)
    return None if r.returncode == 0 and r.stdout.strip() else (r.stderr[-600:] or "no output")


def main() -> int:
    unknown = [a for a in sys.argv[1:] if a not in {"--write", "--check"}]
    if unknown:
        print("usage: run_demos.py [--write | --check]\nwithout an option, every demo is run")
        return 0 if unknown == ["--help"] else 2
    if "--write" in sys.argv:
        FOLDER.mkdir(parents=True, exist_ok=True)
        for name, texts in NOTEBOOKS.items():
            (FOLDER / f"{name}.ipynb").write_text(notebook(name, texts), encoding="utf-8", newline="\n")
    old = stale()
    if old:
        print("notebook files differ from tools/run_demos.py:", ", ".join(old))
        return 1
    if "--write" in sys.argv or "--check" in sys.argv:
        print(f"{len(NOTEBOOKS)} notebooks are up to date")
        return 0
    os.environ.setdefault("SANSQRIT_HOME", tempfile.mkdtemp())
    demos = [(p, run_notebook) for p in [*sorted(FOLDER.glob("*.ipynb")), ROOT / "examples/v2/alpha6_workshop.ipynb"]] + [(p, run_script) for p in sorted((ROOT / "examples/v2").glob("*.py"))]

    def one(job):
        started = time.perf_counter()
        try:
            problem = job[1](job[0])
        except Exception as error:
            problem = f"{type(error).__name__}: {error}"
        return job[0].name, problem, time.perf_counter() - started
    failed = 0
    with ThreadPoolExecutor(2) as pool:
        for name, problem, seconds in pool.map(one, demos):
            failed += problem is not None
            print(f"{'FAILED' if problem else 'ok':<7}{name:<34}{seconds:6.1f} s" + (f"\n{problem}" if problem else ""), flush=True)
    print(f"{len(demos) - failed} of {len(demos)} demos passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
