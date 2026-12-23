"""The board of compilers, the reproducible build and the release data of Alpha 30."""
import importlib
import importlib.util
import json
import math
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

import sansqrit as sq
from sansqrit import catalog
from sansqrit.board_a30 import board_circuits, board_compilers, board_table, correctness_board, same_effect
from sansqrit.catalog.status_a30 import CHANGES
from sansqrit.compiler_a7 import equivalent_instrument
from sansqrit.errors import FeatureNotAvailableError, ValidationError
from sansqrit.quantum.circuit_ir import INSTRUCTION_SET, CircuitIR

TREE = Path(os.environ.get("SANSQRIT_SOURCE_TREE", Path(__file__).resolve().parents[1]))
TOOL = TREE / "tools/reproducible_build.py"


def rebuilt(c, keep=lambda i: True):
    out = CircuitIR(c.n_qubits, c.n_clbits)
    for i in c:
        if keep(i):
            out.append(i.name, i.qubits, i.params, clbits=i.clbits, condition=i.condition)
    return out


# ------------------------------------------------------------------ board
def test_the_compilers_of_this_package_are_right_everywhere():
    rows = correctness_board({k: v for k, v in board_compilers().items() if k.startswith("Sansqrit")}, board_circuits(), repeats=1)
    assert len(rows) == 36 and {r["status"] for r in rows} == {"correct"}, [(r["circuit"], r["compiler"], r["status"], r["detail"]) for r in rows if r["status"] != "correct"]


def test_mistakes_refusals_and_crashes_stay_on_the_board():
    def crash(c):
        raise RuntimeError("no | way")

    def refuse(c):
        raise FeatureNotAvailableError("not here")

    def turn(c, by):
        return rebuilt(c).append("Rz", [0], [by])
    compilers = {"drops T": lambda c: rebuilt(c, lambda i: i.name != "T"), "ignores conditions": lambda c: rebuilt(c, lambda i: i.condition is None), "small": lambda c: turn(c, 1e-5), "tiny": lambda c: turn(c, 1e-9),
                 "crash": crash, "refuse": refuse, "same": rebuilt}
    rows = correctness_board(compilers, board_circuits(), repeats=1)
    of = {(r["compiler"], r["circuit"]): r for r in rows}
    assert len(rows) == len(compilers) * 12
    assert of["drops T", "random Clifford and T, 5 qubits"]["status"] == "wrong" and of["drops T", "GHZ, 6 qubits"]["status"] == "correct"
    assert of["ignores conditions", "teleportation with corrections"]["status"] == "wrong"
    assert of["small", "random rotations, 5 qubits"]["status"] == "approximate" and of["tiny", "random rotations, 5 qubits"]["status"] == "correct"
    assert {of["same", c]["status"] for c in board_circuits()} == {"correct"}
    assert {of["crash", c]["status"] for c in board_circuits()} == {"failed"} and {of["refuse", c]["status"] for c in board_circuits()} == {"refused"}
    text = board_table(rows)
    lines = text.splitlines()
    assert len(lines) == len(rows) + 2 and all(x.count("|") == 8 for x in lines) and "**wrong**" in text and "no / way" in text
    with pytest.raises(ValidationError):
        board_table([{**rows[0], "status": "best"}])


def test_the_check_agrees_with_the_simulator_and_with_exact_instruments():
    names = [g for g in INSTRUCTION_SET]
    for seed in range(40):
        rng = np.random.default_rng(seed)
        a = CircuitIR(4)
        for _ in range(12):
            g = names[rng.integers(len(names))]
            n, p = INSTRUCTION_SET[g]
            a.append(g, rng.permutation(4)[:n or 4].tolist(), rng.uniform(-3, 3, p).tolist())
        b = rebuilt(a)
        if seed % 2:
            b.append("Rx", [int(rng.integers(4))], [float(rng.uniform(1e-3, 2))])
        x, y = a.unitary_matrix(), b.unitary_matrix()
        k = np.vdot(y, x)
        want = float(np.abs(x - y * (k / abs(k) if abs(k) > 1e-12 else 1)).max())
        same, gap = same_effect(a, b)
        assert same is (seed % 2 == 0) and abs(gap - want) < 1e-12
    for flip in (0, 1):
        a, b = CircuitIR(2, 2).h(0), CircuitIR(2, 2).h(0)
        for c in (a, b):
            c.measure(0, 0)
            c.append("X", [1], condition=(0, 1))
            c.reset(0)
        b.append("X", [flip], condition=(0, 1)).append("X", [flip], condition=(0, 1 if flip else 0))
        assert same_effect(a, b)[0] is equivalent_instrument(a, b) is bool(flip)
    assert same_effect(CircuitIR(2), CircuitIR(3)) == (False, math.inf)
    big = CircuitIR(6, 1).h(0)
    big.measure(0, 0)
    assert same_effect(big, big)[0] is None


@pytest.mark.parametrize("package", ["qiskit", "pytket", "pyzx"])
def test_other_compilers_get_a_fair_place(package):
    pytest.importorskip(package)
    names = [k for k in board_compilers() if k.lower().startswith(package)]
    if not names:
        pytest.skip("this version reports no final order of the qubits")
    rows = correctness_board({k: board_compilers()[k] for k in names}, board_circuits(), repeats=1)
    bad = [(r["circuit"], r["compiler"], r["status"], r["detail"]) for r in rows if r["status"] in {"wrong", "failed"}]
    assert not bad and sum(r["status"] == "correct" for r in rows) >= 9 * len(names)


def test_the_order_that_qiskit_leaves_is_kept():
    qiskit = pytest.importorskip("qiskit")
    if int(qiskit.__version__.split(".")[0]) < 1:
        pytest.skip("this version reports no final order of the qubits")
    from sansqrit.interop import from_qiskit, to_qiskit
    c = CircuitIR(3).h(0).cx(0, 1).append("Rz", [1], [0.3]).append("SWAP", [0, 2]).append("SWAP", [1, 2])
    t = from_qiskit(qiskit.transpile(to_qiskit(c), basis_gates=["rz", "sx", "x", "cx"], optimization_level=3, seed_transpiler=1))
    order = t.metadata["qiskit_final_index_layout"]
    v = t.statevector()
    w = np.array([v[sum((k >> q & 1) << order[q] for q in range(3))] for k in range(8)])
    assert sorted(order) == [0, 1, 2] and order != [0, 1, 2] and abs(np.vdot(w, c.statevector())) == pytest.approx(1, abs=1e-9)


# ------------------------------------------------------------------ build
@pytest.fixture(scope="module")
def tool():
    if not TOOL.is_file():
        pytest.skip("needs the source tree")
    spec = importlib.util.spec_from_file_location("reproducible_build", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def wheel(path, files, when):
    with zipfile.ZipFile(path, "w") as z:
        for name, text in files:
            z.writestr(zipfile.ZipInfo(name, (when, 1, 1, 0, 0, 0)), text)
    return path


def test_packing_removes_order_and_time_but_no_difference_in_content(tool, tmp_path):
    a = wheel(tmp_path / "a.whl", [("p/x.py", "1"), ("p-1.dist-info/RECORD", "r"), ("p/a.py", "2")], 2020)
    b = wheel(tmp_path / "b.whl", [("p/a.py", "2"), ("p/x.py", "1"), ("p-1.dist-info/RECORD", "r")], 2026)
    c = wheel(tmp_path / "c.whl", [("p/a.py", "2"), ("p/x.py", "3"), ("p-1.dist-info/RECORD", "r")], 2026)
    out = []
    for k, x in enumerate((a, b, c)):
        (tmp_path / str(k)).mkdir()
        tool.pack_wheel(x, tmp_path / str(k) / "p-1.whl")
        out.append(tmp_path / str(k) / "p-1.whl")
    assert out[0].read_bytes() == out[1].read_bytes() != out[2].read_bytes()
    record = {"place": tool.place(), "archives": {"p-1.whl": {"sha256": tool.digest(out[0].read_bytes()), "files": tool.contents(out[0])}}}
    assert tool.compare([out[1]], record) == ([], [])
    problems, _ = tool.compare([out[2]], record)
    assert any("p/x.py has other content" in x for x in problems) and any("another hash" in x for x in problems)
    problems, remarks = tool.compare([out[1]], {"place": "elsewhere", "archives": {"p-1.whl": {**record["archives"]["p-1.whl"], "sha256": "0"}}})
    assert problems == [] and len(remarks) == 1  # another compression library is a remark, other content is not
    assert tool.compare([], record)[0]


def test_the_record_belongs_to_this_version_and_these_tools(tool):
    if not tool.MANIFEST.is_file():
        pytest.skip("written just before a release")
    m = json.loads(tool.MANIFEST.read_text(encoding="utf-8"))
    assert m["tools"] == tool.pinned() and set(tool.pinned()) >= {"build", "setuptools", "wheel"}
    assert set(m["archives"]) == {f"sansqrit-{sq.__version__}-py3-none-any.whl", f"sansqrit-{sq.__version__}.tar.gz"}


# ------------------------------------------------------------------ release
def test_version_and_rows():
    rows = {r["id"]: r for r in catalog.rows()}
    assert sq.__version__ == "2.0.0a30" and len(CHANGES) == 14
    assert all(rows[k]["status"] == "available" and rows[k]["apis"] == v[1] and rows[k]["note"] == v[2] for k, v in CHANGES.items())


def test_every_named_function_exists_without_other_packages():
    for _, apis, _ in CHANGES.values():
        for a in apis:
            if a.startswith("tools/"):
                continue
            _, module, *names = a.split(".")
            x = importlib.import_module("sansqrit." + module)
            for n in names:
                x = getattr(x, n)


def test_new_names_load_from_the_package():
    for name, module in {"rewrite_circuit": "rewrite_a30", "compile_source": "pipeline_a30", "explain_page": "report_a30", "CompileServer": "service_a30", "MetricLog": "metrics_a30", "ansatz_compile": "shape_a30", "pauli_circuit": "shape_a30"}.items():
        assert getattr(sq, name).__module__ == "sansqrit." + module
