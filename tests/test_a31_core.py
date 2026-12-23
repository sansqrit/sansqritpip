"""Alpha 31: one core behind all simulations, one planner in front of all engines, and every algorithm through both."""
import ast
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sansqrit
from sansqrit import core_a31, planner_a31
from sansqrit.core_a31 import core_mode, current_mode, evolve_structured, gate_parts
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.planner_a31 import ENGINES, engine_table, enter, execute, memory_budget, plan_execution, trace
from sansqrit.quantum.circuit_ir import INSTRUCTION_SET, CircuitIR
from sansqrit.quantum.observables import PauliSum

PACKAGE = Path(sansqrit.__file__).parent


def random_circuit(seed, n, gates=25, names=None, phase=0.2):
    rng = np.random.default_rng(seed)
    names = [g for g in (names or INSTRUCTION_SET) if (INSTRUCTION_SET[g][0] or 3) <= n]
    c = CircuitIR(n, global_phase=phase)
    for _ in range(gates):
        g = names[rng.integers(len(names))]
        k, p = INSTRUCTION_SET[g]
        c.append(g, rng.permutation(n)[:k or 3].tolist(), rng.uniform(-3, 3, p).tolist())
    return c


def by_definition(c, psi):
    """Every gate as a full matrix from its definition; no code of the simulators."""
    from sansqrit.quantum.simulator import instruction_matrix
    n = c.n_qubits
    for i in c:
        m, q = np.asarray(instruction_matrix(i)), list(i.qubits)
        index = np.arange(1 << n)
        inside = sum((index >> b & 1) << len(q) - 1 - j for j, b in enumerate(q))
        rest = index & ~sum(1 << b for b in q)
        full = np.where(rest[:, None] == rest[None], m[inside[:, None], inside[None]], 0)
        psi = full @ psi
    return psi * np.exp(1j * c.global_phase)


# ------------------------------------------------------------------ core
@pytest.mark.parametrize("seed", range(25))
def test_structured_kernels_do_what_the_matrices_say(seed):
    n = 3 + seed % 5
    c = random_circuit(seed, n)
    rng = np.random.default_rng(seed)
    m = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    c.append("unitary", rng.permutation(n)[:2].tolist(), matrix=m)
    v = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    assert np.abs(evolve_structured(c, v) - by_definition(c, v)).max() < 1e-12


def test_all_modes_agree_and_check_really_compares(monkeypatch):
    c = random_circuit(3, 6)
    want = by_definition(c, np.eye(64)[0])
    assert current_mode() in core_a31.MODES
    for mode in core_a31.MODES:
        with core_mode(mode):
            assert current_mode() == mode
            assert np.abs(c.statevector() - want).max() < 1e-12
    before = core_a31.stats["checked"]
    with core_mode("check"):
        c.statevector()
        assert core_a31.stats["checked"] > before
        kernel = core_a31.apply_structured

        def slightly_wrong(psi, *rest):  # the kernels work in place
            kernel(psi, *rest)
            psi *= 1.0001
            return psi
        monkeypatch.setattr(core_a31, "apply_structured", slightly_wrong)
        with pytest.raises(VerificationError):
            random_circuit(5, 6).statevector()
    with pytest.raises(ValidationError):
        with core_mode("fast"):
            pass


def test_the_environment_can_switch_back_to_the_old_core():
    code = "from sansqrit import core_a31 as c; from sansqrit.quantum.circuit_ir import CircuitIR; x = CircuitIR(13)\nfor q in range(13): x.h(q)\nprint(c.current_mode(), round(abs(x.statevector()[5]) ** 2 * 2 ** 13, 9), c.stats['structured'] > 0)"
    for mode, used in (("reference", "False"), ("structured", "True")):
        r = subprocess.run([sys.executable, "-c", code], env={**os.environ, "SANSQRIT_CORE": mode, "PYTHONPATH": os.pathsep.join(filter(None, [str(PACKAGE.parent), os.environ.get("PYTHONPATH")]))}, capture_output=True, text=True)
        assert r.stdout.split() == [mode, "1.0", used], r.stderr
    r = subprocess.run([sys.executable, "-c", code], env={**os.environ, "SANSQRIT_CORE": "quick", "PYTHONPATH": str(PACKAGE.parent)}, capture_output=True, text=True)
    assert r.returncode and "SANSQRIT_CORE" in r.stderr


def test_gate_parts_find_the_structure():
    from sansqrit.quantum.matrices import gate_matrix
    count = lambda g, k, *p: len(gate_parts(np.asarray(gate_matrix(g, p, k))))
    assert count("T", 1) == 1  # one half of the vector gets a factor
    assert count("CNOT", 2) <= 2 and count("CZ", 2) == 1


# ------------------------------------------------------------------ planner
def _enter_calls(tree):
    return {n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) == "enter" and n.args and isinstance(n.args[0], ast.Constant)}


def test_every_engine_of_the_package_goes_through_the_same_entry():
    """Read from the source: each declared entry point lives in a module that calls ``enter`` with a declared name, and nobody uses an undeclared one."""
    calls = {}
    for p in PACKAGE.rglob("*.py"):
        found = _enter_calls(ast.parse(p.read_text(encoding="utf-8")))
        if found:
            calls[p.relative_to(PACKAGE).with_suffix("").as_posix().replace("/", ".")] = found
    assert set().union(*calls.values()) <= set(ENGINES)
    for e in ENGINES.values():
        assert any(e.name in found for found in calls.values()), e.name
        for entry in e.entries:
            module, _, name = entry.rpartition(".")
            found = __import__(f"sansqrit.{module}", fromlist=[name])
            assert hasattr(found, name), entry
    simulators = {n.name for p in PACKAGE.rglob("*.py") for n in ast.parse(p.read_text(encoding="utf-8")).body if isinstance(n, ast.ClassDef) and n.name.endswith(("Engine", "Simulator", "Emulator"))}
    named = {x.rpartition(".")[2] for e in ENGINES.values() for x in e.entries}
    assert simulators - named <= {"MatrixEngine", "TemplateEngine", "BlockProductEngine", "HybridMatrixEngine", "LookupEngine", "PulseSimulator", "FeedbackSimulator"} | {s for s in simulators if s.startswith("_")} | _not_state_engines(simulators - named)


def _not_state_engines(names):
    """Classes with such a name that start no state of their own: their module calls no kernel except through a declared engine."""
    out = set()
    for p in PACKAGE.rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        for n in ast.parse(text).body:
            if isinstance(n, ast.ClassDef) and n.name in names:
                body = ast.get_source_segment(text, n)
                if "1 << n" not in body and "1<<n" not in body or "enter(" in text or "StatevectorSimulator" in body:
                    out.add(n.name)
    return out


def test_old_engines_are_traced_and_obey_the_budget():
    from sansqrit.engine import QuantumEngine
    for backend, name in (("sparse", "sparse"), ("stabilizer", "tableau"), ("mps", "mps"), ("density", "density"), ("hierarchical", "hierarchical")):
        with trace() as seen:
            e = QuantumEngine.create(3, backend=backend)
            e.H(0)
        assert name in [x for x, _ in seen], (backend, seen)
    with trace() as seen:
        CircuitIR(2).h(0).statevector()
    assert seen == [("dense", 2)]
    with memory_budget(1000):
        CircuitIR(5).h(0).statevector()
        with pytest.raises(ResourceLimitExceeded, match="1,000 are allowed"):
            CircuitIR(7).h(0).statevector()
        with memory_budget(10 ** 9), pytest.raises(ResourceLimitExceeded):  # an inner block cannot raise the limit
            CircuitIR(7).h(0).statevector()
    CircuitIR(7).h(0).statevector()
    with pytest.raises(FeatureNotAvailableError, match="not declared"):
        enter("magic", 2)
    with pytest.raises(ValidationError):
        with memory_budget(0):
            pass


@pytest.mark.parametrize("seed", range(24))
def test_every_engine_gives_the_right_answer_or_a_reason(seed):
    n = 2 + seed % 5
    c = random_circuit(seed, n, 1 + seed, ["H", "S", "CNOT", "CZ", "X", "Y", "SX", "SWAP", "CY"] if seed % 3 == 0 else None)
    psi = by_definition(c, np.eye(1 << n)[0])
    rng = np.random.default_rng(seed)
    o = PauliSum(n, {"".join(rng.choice(list("IXYZ"), n)): 1.5, "Z" * n: -.3})
    want = float(np.vdot(psi, o.to_matrix() @ psi).real)
    answered = 0
    for name, engine in ENGINES.items():
        for task in engine.tasks:
            options = {"expectation": {"observable": o}, "amplitude": {"basis": (0, 1)}, "counts": {"shots": 20000, "seed": 3}}.get(task, {})
            try:
                r = execute(c, task, engine=name, **options)
            except (FeatureNotAvailableError, ResourceLimitExceeded) as exc:
                assert len(str(exc)) > 20
                continue
            answered += 1
            assert r.plan.engine == name and r.plan.exact
            if task == "state":
                got = np.zeros(1 << n, complex)
                for k, v in (r.value.items() if isinstance(r.value, dict) else enumerate(r.value)):
                    got[k] = v
                assert np.abs(got - psi).max() < 1e-9
            elif task == "expectation":
                assert abs(r.value - want) < 1e-9
            elif task == "amplitude":
                assert max(abs(r.value[b] - psi[b]) for b in (0, 1)) < 1e-9
            else:
                f = np.zeros(1 << n)
                for k, m in r.value.items():
                    f[int(k, 2)] = m / 20000
                assert np.abs(f - np.abs(psi) ** 2).sum() / 2 < 0.06
    assert answered >= 6


def chain(n, layers=3):
    c = CircuitIR(n)
    for k in range(layers):
        for q in range(n):
            c.append("Ry", [q], [.3 + .1 * q + k])
        for q in range(k % 2, n - 1, 2):
            c.cx(q, q + 1)
    return c


def test_plans_for_wide_circuits_name_reasons_and_limits():
    ghz = CircuitIR(300).h(0)
    for q in range(299):
        ghz.cx(q, q + 1)
    p = plan_execution(ghz, "counts")
    assert p.engine in {"stabilizer", "basis"} and p.exact and "dense" in p.refused and p.bytes <= p.max_bytes
    text = p.explain()
    assert "not dense" in text and "bytes" in text and p.to_dict()["refused"]["dense"]
    r = execute(ghz, "counts", shots=50, seed=1)
    assert set(r.value) <= {"0" * 300, "1" * 300} and sum(r.value.values()) == 50
    wide = chain(40)
    mean, one = execute(wide, "expectation", observable={20: "Z"}), execute(wide, "amplitude")
    assert mean.plan.engine == "cone" and one.plan.engine in {"tensors", "train"}
    other = execute(wide, "expectation", observable={20: "Z"}, engine="train")
    assert mean.value == pytest.approx(other.value, abs=1e-9)
    # refusals: too little memory, a gate outside the family, a measurement inside
    with pytest.raises(ResourceLimitExceeded, match="no engine can calculate state"):
        execute(wide, "state")
    with pytest.raises(FeatureNotAvailableError, match="Clifford"):
        execute(wide, "counts", engine="stabilizer")
    inside = CircuitIR(2, 2).h(0).measure(0, 0)
    inside.append("X", [1], condition=(0, 1)).measure(1, 1)
    r = execute(inside, "counts", shots=400, seed=2)
    assert r.plan.engine == "dense" and set(r.value) == {"00", "11"} and "while it runs" in r.plan.refused["basis"]


def test_approximation_needs_permission_and_reports_its_bound():
    c = CircuitIR(24)
    rng = np.random.default_rng(0)
    for k in range(12):
        for q in range(24):
            c.append("U3", [q], rng.uniform(-3, 3, 3).tolist())
        for q in range(k % 2, 23, 2):
            c.append("CZ", [q, q + 1])
    limit = 1 << 26
    with pytest.raises(FeatureNotAvailableError, match="allow_approximate"):
        plan_execution(c, "amplitude", engine="train", max_bytes=limit)
    p = plan_execution(c, "amplitude", engine="train", max_bytes=1 << 30, allow_approximate=True)
    assert not p.exact and "256 numbers" in p.approximation
    small = random_circuit(1, 6, 30)
    r = execute(small, "amplitude", engine="train", allow_approximate=True)
    assert r.plan.exact and r.error_bound < 1e-9  # small bonds are kept complete


def test_bad_questions_are_refused():
    from sansqrit.quantum.parameters import Parameter
    c = CircuitIR(2).h(0)
    for args, options in (((c, "weather"), {}), ((c, "expectation"), {}), ((c, "counts"), {"observable": {0: "Z"}}), ((c, "expectation"), {"observable": {5: "Z"}}), ((c, "amplitude"), {"basis": 9}), ((c, "counts"), {"shots": 0}),
                          ((CircuitIR(1).append("Rx", [0], [Parameter("a")]), "counts"), {}), ((CircuitIR(1, 1).measure(0, 0), "state"), {})):
        with pytest.raises(ValidationError):
            execute(*args, **options)
    with pytest.raises(FeatureNotAvailableError):
        execute(c, engine="oracle")
    table = engine_table()
    assert len(table) == len(ENGINES) and {"engine", "tasks", "exact", "available"} <= set(table[0])
    assert planner_a31.TASKS == ("counts", "state", "expectation", "amplitude")


# ------------------------------------------------------------------ algorithms
def test_phase_estimation_reads_the_phase():
    """Until Alpha 30 the inverse transform got its qubits in the wrong order and the result was wrong."""
    from sansqrit.algorithms import quantum_phase_estimation
    from sansqrit.quantum import textbook
    for k in (1, 3, 5, 6):
        r = quantum_phase_estimation(k / 8, 3)
        value = r["phase"] if isinstance(r, dict) else getattr(r, "phase", r)
        while isinstance(value, (tuple, list)):
            value = value[0]
        assert float(value) == pytest.approx(k / 8), (k, r)
        u = np.diag([1, np.exp(2j * np.pi * k / 8)])
        t = textbook.phase_estimation(u, [0, 1], 3, seed=1)
        assert t.answer == pytest.approx(k / 8)


def test_superdense_coding_keeps_the_order_of_its_bits():
    from sansqrit.algorithms import superdense_coding
    for a in (0, 1):
        for b in (0, 1):
            assert tuple(int(x) for x in superdense_coding(a, b)[:2]) == (a, b)


def test_every_library_algorithm_runs_on_the_core_and_is_right():
    from sansqrit.routes_a31 import algorithm_routes
    rows = algorithm_routes()
    assert len(rows) >= 39
    for r in rows:
        assert r["right"] and r["right_with_reference"] and r["label_right"], r
        assert set(e for e in r["engines"]) <= set(ENGINES), r
    assert sum(r["vectors_compared"] > 0 for r in rows) > 15
    with pytest.raises((ValidationError, KeyError)):
        algorithm_routes("time travel")


def test_fourier_transform_matches_its_matrix():
    from sansqrit.quantum.circuit_ir import qft_circuit
    n = 4
    w = np.exp(2j * math.pi / 16)
    f = np.array([[w ** (j * k) for k in range(16)] for j in range(16)]) / 4
    for mode in ("reference", "check"):
        with core_mode(mode):
            columns = []
            for k in range(16):
                c = CircuitIR(n)
                for q in range(n):
                    if k >> q & 1:
                        c.x(q)
                for i in qft_circuit(n):
                    c.append(i.name, i.qubits, i.params)
                columns.append(c.statevector())
            assert np.abs(np.stack(columns, 1) - f).max() < 1e-12


# ------------------------------------------------------------------ the report
def _report_tool():
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    if not (root / "docs/core_report.json").is_file():
        pytest.skip("needs the source tree")
    spec = importlib.util.spec_from_file_location("core_report", root / "tools/core_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_report_belongs_to_its_numbers_and_shows_what_is_slower():
    import json
    tool = _report_tool()
    r = json.loads(tool.NUMBERS.read_text(encoding="utf-8"))
    assert tool.text(r) == tool.REPORT.read_text(encoding="utf-8")
    assert all(v <= tool.LIMITS[k] for k, v in tool.gaps(r).items()) and set(tool.gaps(r)) == set(tool.LIMITS)
    text = tool.text(r)
    assert "No method in this package is new" in text and "were slower in" in text
    assert any(x["failure"] for x in r["forms"])  # refused cases stay in the table
    for _, module, source, _ in tool.KNOWN:
        assert source and all((PACKAGE / f"{m.strip().strip('`')}.py").is_file() for m in module.split(",")), module
    r["kernels"][0]["difference"] = 1e-3
    assert tool.gaps(r)["kernels"] > tool.LIMITS["kernels"]


def test_the_check_fails_when_a_result_differs(monkeypatch, capsys):
    import json
    tool = _report_tool()
    r = json.loads(tool.NUMBERS.read_text(encoding="utf-8"))
    monkeypatch.setattr(tool, "measure", lambda: r)
    assert tool.main(["--check"]) == 0
    r["partition"][0]["mean_difference"] = 1e-6
    assert tool.main(["--check"]) == 1 and "partition" in capsys.readouterr().out


# ------------------------------------------------------------------ the release
def test_version_and_rows():
    import importlib

    import sansqrit as sq
    from sansqrit import catalog
    from sansqrit.catalog.status_a31 import CHANGES
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a31" and len(CHANGES) == 36
    assert all(rows[k]["status"] == "available" and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] and len(v[2]) <= 240 for k, v in CHANGES.items())
    for _, apis, _ in CHANGES.values():
        for a in apis:
            if not a.startswith("tools/"):
                _, module, *names = a.split(".")
                x = importlib.import_module("sansqrit." + module)
                for n in names:
                    x = getattr(x, n)
    for name in ("execute_circuit", "plan_execution", "core_mode", "qnode", "compiled_sweep", "explain_forms", "version_table"):
        assert callable(getattr(sq, name))
