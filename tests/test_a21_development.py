"""Alpha 21 checks that need only the base installation."""
import datetime as dt
import os
import re
import sqlite3
from contextlib import closing
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

import sansqrit as sq
from sansqrit import qec
from sansqrit.circuit import Circuit
from sansqrit.errors import FeatureNotAvailableError, QuantumError, ResourceLimitExceeded, SansqritError, ValidationError
from sansqrit.quantum import CircuitIR
from sansqrit.quantum.circuit_ir import INSTRUCTION_SET


def _anticommute(a, b):
    b = dict((q, p) for p, q in b)
    return sum(q in b and b[q] != p for p, q in a) % 2


def syndrome_of(code, error):
    return [_anticommute(error, qec._parse_pauli_term(s)) if len({q for _, q in error}) == len(error)
            else sum(_anticommute([e], qec._parse_pauli_term(s)) for e in error) % 2 for s in code.stabilizers]


def residual_is_trivial(code, ops):
    """Error times correction commutes with every check and with both logical operators."""
    terms = [*code.stabilizers, code.logical_x, code.logical_z]
    return all(sum(_anticommute([e], qec._parse_pauli_term(t)) for e in ops) % 2 == 0 for t in terms)


def test_version_and_catalog_counts():
    assert sq.__version__ == "2.0.0a21"
    from sansqrit.catalog.status_a21 import CHANGES
    for row, (status, apis, note) in CHANGES.items():
        assert sq.catalog.get(row)["status"] == status and apis and note


# ------------------------------------------------------------------ surface code
@pytest.mark.parametrize("d", [3, 5, 7])
def test_surface_code_is_a_real_distance_d_code(d):
    code = qec.surface_code(d)
    checks = [qec._parse_pauli_term(s) for s in code.stabilizers]
    lx, lz = qec._parse_pauli_term(code.logical_x), qec._parse_pauli_term(code.logical_z)
    assert len(checks) == d * d - 1  # 2.0.0a20 had (d-1)^2
    assert all(not _anticommute(a, b) for a, b in combinations(checks, 2))
    assert all(not _anticommute(c, l) for c in checks for l in (lx, lz)) and _anticommute(lx, lz)
    rows = [sum(1 << (q + (code.n if p == "Z" else 0)) for p, q in c) for c in checks]
    rank = 0
    while rows:
        r = rows.pop()
        if r:
            rank += 1
            rows = [x ^ r if x & (r & -r) else x for x in rows]
    assert rank == d * d - 1


def test_surface_code_has_no_logical_error_below_distance():
    code = qec.surface_code(3)
    for p in "XZ":
        for w in (1, 2):
            for qs in combinations(range(9), w):
                err = [(p, q) for q in qs]
                assert any(syndrome_of(code, err)) or residual_is_trivial(code, err)


def test_surface_decoder_corrects_every_correctable_error():
    for d in (3, 5):
        code = qec.surface_code(d)
        for w in range((d - 1) // 2 + 1):
            for qs in combinations(range(code.n), w):
                for p in "XZ":
                    err = [(p, q) for q in qs]
                    assert residual_is_trivial(code, err + qec.SurfaceCodeDecoder().decode(code, syndrome_of(code, err)))
    with pytest.raises(SansqritError):
        qec.SurfaceCodeDecoder().decode(qec.surface_code(3), [0, 1])
    with pytest.raises(SansqritError, match="budget"):
        qec.SurfaceCodeDecoder(max_patterns=5).decode(qec.surface_code(3), [1] * 8)


def test_surface_code_corrects_an_error_on_the_engine():
    e = sq.QuantumEngine.create(17, seed=1)
    l = qec.logical_qubit("surface", distance=3)
    qec.encode(e, l)
    first = qec.syndrome_and_correct(e, l, ancilla_base=9)  # projects |0...0> into the code space
    for a in range(9, 17):
        if first.syndrome[a - 9]:
            e.X(a)
    qec.inject_error(e, l, "X", 4)
    r = qec.syndrome_and_correct(e, l, ancilla_base=9)
    assert any(r.syndrome) and r.corrections == [("X", 4)]
    for a in range(9, 17):
        if r.syndrome[a - 9]:
            e.X(a)
    assert qec.measure_syndrome(e, l, ancilla_base=9) == (0,) * 8


# ------------------------------------------------------------------ OpenQASM 3
STDGATES = {"p", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "rx", "ry", "rz", "cx", "cy", "cz", "cp", "crx", "cry", "crz", "ch",
            "swap", "ccx", "cswap", "cu", "CX", "phase", "cphase", "id", "u1", "u2", "u3"}


@pytest.mark.parametrize("name", sorted(INSTRUCTION_SET))
def test_qasm3_uses_only_standard_gates_and_round_trips(name):
    width, k = INSTRUCTION_SET[name]
    c = CircuitIR(4).append(name, [2, 0, 3, 1][:width or 4], (0.3, -0.8, 1.9)[:k])
    try:
        text = c.to_qasm3()
    except ValidationError as exc:
        assert exc.code == "SQ-232" and name in {"CU", "iSWAP", "SqrtSWAP", "fSWAP", "ECR"}
        return
    for line in text.splitlines()[3:]:
        gate = re.sub(r"^(?:(?:inv|ctrl(?:\(\d+\))?) @ )*", "", line)
        assert re.match(r"\w+", gate).group() in STDGATES, line
    u, v = CircuitIR.from_qasm(text).unitary_matrix(), c.unitary_matrix()
    assert abs(abs(np.vdot(u, v)) - 16) < 1e-9


def test_legacy_qasm3_never_drops_a_gate():
    text = Circuit(2).RXX(0, 1, 0.4).SXdg(1).qasm3()
    u = CircuitIR.from_qasm(text).unitary_matrix()
    v = CircuitIR.from_legacy(Circuit(2).RXX(0, 1, 0.4).SXdg(1)).unitary_matrix()
    assert abs(abs(np.vdot(u, v)) - 4) < 1e-9
    with pytest.raises(ValidationError):
        Circuit(2).add("ECR", 0, 1).qasm3()  # 2.0.0a20 wrote a comment and lost the gate


# ------------------------------------------------------------------ backend contract
def test_every_backend_rejects_unsupported_work_before_running(monkeypatch):
    from sansqrit.capability_a21 import LEGACY, check_backend, support_matrix
    from sansqrit.engine import QuantumEngine

    def never(*a, **k):
        raise AssertionError("engine was created before the capability check")
    monkeypatch.setattr(QuantumEngine, "create", never)
    bad = {"stabilizer": Circuit(2).H(0).add("T", 1), "mps": Circuit(3).H(0).Toffoli(0, 1, 2), "density": Circuit(3).CCZ(0, 1, 2),
           "hierarchical": Circuit(12).CNOT(0, 11).Toffoli(0, 1, 2), "gpu": Circuit(33).H(0), "distributed": Circuit(1).H(0),
           "sparse": Circuit(2).CNOT(0, 5), "sharded": Circuit(2).H(3), "threaded": Circuit(1).X(1)}
    assert set(bad) == {c.backend for c in LEGACY}
    for backend, c in bad.items():
        with pytest.raises(SansqritError):
            c.run(backend=backend)
    with pytest.raises(QuantumError, match="unknown backend"):
        Circuit(1).H(0).run(backend="sprase")
    with pytest.raises(QuantumError):
        Circuit(1).H(0).run(backend="sparse", shots=0)
    rows = {(r["family"], r["backend"]): r for r in support_matrix(CircuitIR(3).h(0).ccx(0, 1, 2))}
    assert not rows["legacy", "mps"]["accepted"] and not rows["typed", "stabilizer"]["accepted"] and rows["legacy", "sparse"]["accepted"]
    assert all(r["accepted"] or r["reason"] for r in rows.values())
    with pytest.raises(SansqritError):
        check_backend(CircuitIR(1, 1).h(0).measure(0, 0), "sparse", family="legacy")


def test_contract_agrees_with_what_engines_actually_do():
    """Accepted gates run and rejected gates really are unsupported, for every engine that runs here."""
    from sansqrit.capability_a21 import LEGACY
    from sansqrit.engine import QuantumEngine
    for cap in LEGACY:
        if cap.backend in {"gpu", "distributed"}:
            continue
        for name, (width, k) in INSTRUCTION_SET.items():
            e = QuantumEngine.create(4, backend=cap.backend, seed=0)
            try:
                e.apply(name, *range(width or 4), params=(0.3, 0.2, 0.1)[:k])
                ran = True
            except SansqritError:
                ran = False
            assert ran == (name in cap.gates), (cap.backend, name)
    with pytest.raises(QuantumError, match="unknown backend"):
        QuantumEngine.create(2, backend="nope")


# ------------------------------------------------------------------ SQL adapter
ROWS = [{"id": 1, "ok": True, "x": 0.1 + 0.2, "day": dt.date(2026, 12, 22), "at": dt.datetime(2026, 12, 22, 9, 30, 0, 5), "note": "é'; DROP TABLE t;--", "raw": b"\x00\xff"},
        {"id": 2 ** 62, "ok": False, "x": 7, "day": None, "at": dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc), "note": None, "raw": b""}]


def test_sql_schema_round_trip_and_provenance(tmp_path):
    from sansqrit.sql_a21 import read_sql, write_sql
    db = tmp_path / "d.db"
    rec = write_sql(ROWS, db, 'odd "name"', source="unit test")
    back = read_sql(db, 'odd "name"')
    assert back["rows"] == ROWS
    assert [type(v) for v in back["rows"][0].values()] == [type(v) for v in ROWS[0].values()]
    assert back["provenance"] == {**rec, "database": "d.db"} and rec["source"] == "unit test"
    with pytest.raises(ValidationError, match="exists"):
        write_sql(ROWS, db, 'odd "name"', source="again")
    with closing(sqlite3.connect(db)) as c, c:
        c.execute('UPDATE "odd ""name""" SET x=9 WHERE id=1')
    with pytest.raises(ValidationError, match="changed"):
        read_sql(db, 'odd "name"')
    for bad in ([{"a": 1}, {"b": 1}], [{"a": 1}, {"a": "x"}], [{"a": float("nan")}], [{"a": 2 ** 70}], [{"a": [1]}], []):
        with pytest.raises(ValidationError):
            write_sql(bad, db, "bad", source="s")
    with pytest.raises(ValidationError):
        read_sql(db, "bad")  # nothing was left behind
    with pytest.raises(ResourceLimitExceeded):
        write_sql(ROWS, db, "big", source="s", max_rows=1)
    os.remove(db)  # Windows refuses this while a handle is open


@pytest.mark.parametrize("ext", ["csv", "parquet"])
def test_files_to_sql_and_back(tmp_path, ext):
    if ext == "parquet":
        pytest.importorskip("pyarrow")
    from sansqrit.data_io import load_table, write_table
    from sansqrit.sql_a21 import read_sql, write_sql
    rows = [{"id": 1, "w": 2.5, "name": "a"}, {"id": 2, "w": -1.25, "name": "b"}]
    path = tmp_path / f"in.{ext}"
    write_table(rows, str(path))
    loaded = load_table(str(path))
    loaded = [dict(r) for r in (loaded[0] if isinstance(loaded, tuple) else loaded)]
    write_sql(loaded, tmp_path / "x.db", "t", source=path.name)
    assert read_sql(tmp_path / "x.db", "t")["rows"] == rows


def test_arrow_table_to_sql_and_back(tmp_path):
    pa = pytest.importorskip("pyarrow")
    from sansqrit.sql_a21 import read_sql, write_sql
    table = pa.table({"i": [1, 2, None], "f": [0.5, None, 2.0], "b": [True, False, None], "s": ["x", None, "z"]})
    write_sql(table.to_pylist(), tmp_path / "x.db", "t", source="arrow")
    assert pa.Table.from_pylist(read_sql(tmp_path / "x.db", "t")["rows"]).equals(table)


# ------------------------------------------------------------------ handles
def test_no_store_leaves_its_database_open():
    """``with sqlite3.connect(...)`` commits but does not close, which locks the file on Windows."""
    src = Path(sq.__file__).parent
    leaks = [f"{p.name}:{k}" for p in src.rglob("*.py") for k, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
             if re.search(r"with\s+sqlite3\.connect", line)]
    assert not leaks, leaks


# ------------------------------------------------------------------ supply chain
def test_sbom_is_transitive_and_reports_exceptions(monkeypatch):
    pytest.importorskip("packaging")
    import importlib.metadata as md
    from email.message import Message
    from sansqrit import supply_chain_a21 as sc

    class Dist:
        def __init__(self, version, requires, **meta):
            self.version, self.requires, self.metadata = version, requires, Message()
            for k, v in meta.items():
                self.metadata[k.replace("_", "-")] = v
    world = {"app": Dist("1", ["Lib_A>=1", "opt; extra == 'x'", "never; python_version < '3'"], License="MIT"),
             "lib-a": Dist("2", ["deep", "gone"], License_Expression="BSD-3-Clause"), "deep": Dist("3", ["app"], License="GPL-3.0"),
             "opt": Dist("4", None)}

    def find(name):
        if name not in world:
            raise md.PackageNotFoundError(name)
        return world[name]
    monkeypatch.setattr(sc.md, "distribution", find)
    s = sc.transitive_sbom("app")
    assert [c["name"] for c in s["components"]] == ["deep", "lib-a"]
    assert {"ref": "pkg:pypi/lib-a@2", "dependsOn": ["pkg:pypi/deep@3"]} in s["dependencies"]
    assert {e["package"]: e["reason"].split(":")[0] for e in s["exceptions"]} == {"deep": "licence needs review", "gone": "required but not installed"}
    s = sc.transitive_sbom("app", extras=["x"])
    assert {"package": "opt", "reason": "no licence metadata"} in s["exceptions"]
    with pytest.raises(ValidationError):
        sc.transitive_sbom("absent")


def test_scan_finds_secrets_and_artifacts_without_printing_them(tmp_path):
    from sansqrit.supply_chain_a21 import scan_tree
    (tmp_path / "ok.py").write_text("x = 1\n")
    assert scan_tree(tmp_path)["clean"]
    token = "ghp_" + "a1B2" * 10
    (tmp_path / "conf.txt").write_text("token=" + token)
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"0")
    (tmp_path / "big.txt").write_bytes(b"0" * 2000)
    r = scan_tree(tmp_path, max_bytes=1000)
    assert {f["file"]: f["problem"].split()[0] for f in r["findings"]} == {"conf.txt": "possible", "__pycache__/a.pyc": "build", "big.txt": "file"}
    assert token not in str(r)
    assert scan_tree(tmp_path, ["ok.py"])["clean"]
