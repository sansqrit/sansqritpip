"""The format table must say exactly what the exporters and readers do; every cell is tried."""
from importlib.util import find_spec

import pytest

import sansqrit as sq
from sansqrit.compiler import decompile, export_circuit
from sansqrit.errors import SansqritError, ValidationError
from sansqrit.formats_a23 import CONSTRUCTS, format_support, same_circuit

CELLS = [(f, k) for f in format_support() for k in CONSTRUCTS]


def write(fmt, c):
    if fmt == "stim":
        from sansqrit.sdk_a21 import to_stim
        return to_stim(c)
    out = export_circuit(c, fmt)
    if fmt == "pennylane":
        import pennylane as qml
        with qml.tape.QuantumTape():
            out(*[0.3] * c.num_parameters)
    if fmt in {"qiskit-py", "cirq-py"}:
        names = {}
        exec(out, names)
        assert "circuit" in names
    return out


def read(fmt, out):
    if fmt == "qpy":
        from sansqrit.compiler_exports import load_qpy
        return load_qpy(out)[0]
    if fmt == "qiskit":
        from sansqrit.interop import from_qiskit
        return from_qiskit(out)
    return decompile(out)


@pytest.mark.parametrize("fmt,construct", CELLS, ids=[f"{f}-{k}".replace(" ", "_") for f, k in CELLS])
def test_every_cell_of_the_table(fmt, construct):
    row = format_support(fmt)
    if row["needs"] and find_spec(row["needs"]) is None:
        pytest.skip(f"needs {row['needs']}")
    c, says = CONSTRUCTS[construct](), row["constructs"][construct]
    if says == "refused":
        with pytest.raises(SansqritError):
            write(fmt, c)
        return
    out = write(fmt, c)
    if says == "read and write":
        assert same_circuit(c, read(fmt, out))
    elif fmt in {"qiskit", "qpy"}:
        with pytest.raises(SansqritError):  # "write" must not hide a working reader
            read(fmt, out)


def test_same_circuit_sees_differences():
    a = CONSTRUCTS["global phase"]()
    b = a.copy()
    b.global_phase = 0.0
    assert same_circuit(a, a.copy()) and not same_circuit(a, b)
    m = CONSTRUCTS["condition on one bit"]()
    other = sq.CircuitIR(2, 1).h(0).measure(0, 0).x(1, condition=(0, 0))
    assert same_circuit(m, m.copy()) and not same_circuit(m, other)
    p = CONSTRUCTS["free parameters"]()
    assert not same_circuit(p, p.bind([0.3])) and not same_circuit(a, sq.CircuitIR(2).h(0))


def test_the_table_in_the_guide_is_current():
    from pathlib import Path
    lines = (Path(sq.__file__).parent / "docs" / "FORMATS.md").read_text(encoding="utf-8").splitlines()
    rows = [[x.strip() for x in line.strip("|").split("|")] for line in lines if line.startswith("|")]
    word = {"yes": "read and write", "write": "write", "no": "refused"}
    names = rows[0][1:]
    assert {n: {r[0]: word[r[k + 1]] for r in rows[2:]} for k, n in enumerate(names)} == {n: v["constructs"] for n, v in format_support().items()}


def test_release_registration():
    from sansqrit.catalog.status_a23 import CHANGES
    from sansqrit.catalog.status_map import STATUS
    assert sq.__version__ == "2.0.0a23" and len(CHANGES) == 19 and all(STATUS[k] == v for k, v in CHANGES.items())


def test_unknown_format():
    with pytest.raises(ValidationError, match="choose from"):
        sq.format_support("qir")


def test_cirq_source_without_barriers():
    text = export_circuit(sq.CircuitIR(2).h(0).barrier().h(1), "cirq-py")
    assert "Barriers are left out" in text and "barrier q" not in text
    assert "Barriers" not in export_circuit(sq.CircuitIR(1).h(0), "cirq-py")
