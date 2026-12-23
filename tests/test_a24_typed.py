"""Single-assignment form, linear types, qubit reuse and the decompiler."""
import dataclasses
import math

import numpy as np
import pytest

import sansqrit as sq
from sansqrit.errors import FeatureNotAvailableError, ValidationError
from sansqrit.frames_a24 import _close, _distribution
from sansqrit.typed_a24 import Loop, check_ssa, check_types, compile_typed, decompile, from_ssa, reuse_qubits, to_ssa
from test_a24_rewrites import random_dynamic


def same(a, b):
    return a.n_qubits == b.n_qubits and [(i.name, i.qubits, i.params, i.clbits, i.condition) for i in a] == [(i.name, i.qubits, i.params, i.clbits, i.condition) for i in b]


def test_single_assignment_round_trip():
    for seed in range(30):
        c = random_dynamic(seed, False)
        s = to_ssa(c)
        check_ssa(s)
        assert same(from_ssa(s), c)
    c = sq.CircuitIR(2, 1).h(0).cx(0, 1).measure(0, 0).x(1, condition=(0, 1))
    assert to_ssa(c).text().splitlines() == ["q0.1 = H q0.0", "q0.2, q1.1 = CNOT q0.1, q1.0", "q0.3, b0.1 = measure q0.2", "q1.2 = X q1.1 if b0.1 == 1", "return b0.1"]


def test_copies_and_unknown_values_are_found():
    s = to_ssa(sq.CircuitIR(1).h(0).x(0))
    change = lambda k, **kw: dataclasses.replace(s, ops=tuple(dataclasses.replace(o, **kw) if j == k else o for j, o in enumerate(s.ops)))
    for bad, text in ((change(1, uses=("q0.0",)), "second time"), (change(1, uses=("q0.5",)), "before"), (change(1, results=("q0.1",)), "defines"), (dataclasses.replace(s, outputs=("b0.1",)), "output")):
        with pytest.raises(ValidationError, match=text):
            check_ssa(bad)


def test_bernstein_vazirani_runs_on_two_qubits():
    n, secret = 5, 0b10110
    c = sq.CircuitIR(n + 1, n).x(n).h(n)
    for q in range(n):
        c.h(q)
    for q in range(n):
        if secret >> q & 1:
            c.cx(q, n)
    for q in range(n):
        c.h(q).measure(q, q)
    small, r = reuse_qubits(c)
    assert r["qubits"] == [6, 2] and r["verified"] is True and _distribution(small) == pytest.approx({"10110": 1.0}) and r["resets_added"] >= 3


def test_reuse_keeps_outcomes_of_random_circuits():
    smaller = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        c = sq.CircuitIR(5, 5)
        for q in range(5):
            c.ry(float(rng.uniform(0, 3)), q)
        for q in range(4):
            if rng.random() < 0.7:
                c.cx(q, q + 1).rz(float(rng.uniform(0, 3)), q + 1).h(q + 1)
        for q in rng.permutation(5):
            c.measure(int(q), int(q))
        if rng.random() < 0.5:
            c.x(4, condition=(0, 1)).measure(4, 4)
        small, r = reuse_qubits(c, verify=True)
        assert small.n_qubits <= 5
        smaller += small.n_qubits < 5
    assert smaller > 20
    with pytest.raises(ValidationError):
        reuse_qubits(sq.CircuitIR(2).h(0))


BELL = """
fn bell(a: qubit, b: qubit) -> (qubit, qubit) {
    a = h(a)
    a, b = cx(a, b)
    return a, b
}
"""


def test_typed_functions_compile_to_the_written_circuit():
    c = compile_typed(BELL + """
fn main(t: angle) -> (qubit, qubit, bit) {
    x = new()
    y = new()
    x, y = bell(x, y)
    x = rz(t, x)
    z = new()          # measured at once
    z = rx(pi / 2, z)
    m = measure(z)
    return y, x, m
}
""", "main", t=0.3)
    want = sq.CircuitIR(3, 1).h(0).cx(0, 1).rz(0.3, 0).rx(math.pi / 2, 2).measure(2, 0)
    assert same(c.circuit, want) and c.results == (("qubit", 1), ("qubit", 0), ("bit", 0)) and c.report["qubits"] == 3
    b = compile_typed(BELL, "bell")
    assert np.allclose(b.circuit.unitary_matrix(), sq.CircuitIR(2).h(0).cx(0, 1).unitary_matrix()) and b.arguments == {"a": 0, "b": 1}


def test_wires_of_dropped_and_forgotten_qubits_are_used_again():
    text = """
fn flag(q: qubit) -> (qubit, bit) {
    s = scratch()
    s = h(s)
    q, s = cz(q, s)
    s = h(s)
    q, s = cx(q, s)
    t = scratch()
    q, t = cx(q, t)
    b = measure(t)
    return q, b
}
fn main(q: qubit) -> (qubit, bit, bit) {
    q = h(q)
    q, a = flag(q)
    q, b = flag(q)
    return q, a, b
}
"""
    c = compile_typed(text, "main")
    assert c.report["qubits"] == 3 and c.report["qubit_values_created"] == 5 and c.report["resets"] == 2
    p = _distribution(c.circuit)
    assert p == pytest.approx({"00": 0.5, "11": 0.5})


@pytest.mark.parametrize("body,message", [
    ("a, b = cx(a, a)\n return a, b", "copied"), ("a = h(a)\n return a, a", "copied"), ("a = h(a)\n return a", "returns 1"), ("m = measure(a)\n a, b = cx(a, b)\n return a, b", "already used on line 3"),
    ("a, b = cx(a, c)\n return a, b", "not defined"), ("a = new()\n return a, b", "forgotten"), ("a = rx(b, a)\n return a, b", "angle is needed"), ("a = foo(a)\n return a, b", "unknown function"),
    ("c = new()\n return a, b", "never used"), ("a = bad(a)\n return a, b", "defined above"), ("a = rx(__import__('os'), a)\n return a, b", "not an angle"), ("a = cx(a, b)\n return a, a", "receive"), ("return a, b\n a = h(a)", "after return")])
def test_type_errors_name_the_line(body, message):
    with pytest.raises(ValidationError, match=message):
        check_types("\nfn bad(a: qubit, b: qubit) -> (qubit, qubit) {\n " + body + "\n}\n" if "bad" not in body else "fn f(a: qubit, b: qubit) -> (qubit, qubit) {\n " + body + "\n}\nfn bad(a: qubit) -> (qubit) {\n return a\n}\n")


def test_scratch_may_be_forgotten_but_a_qubit_may_not():
    check_types("fn f() {\n s = scratch()\n s = h(s)\n}\n")
    with pytest.raises(ValidationError, match="never used"):
        check_types("fn f() {\n s = new()\n s = h(s)\n}\n")


def qft(n):
    c = sq.CircuitIR(n)
    for a in range(n):
        c.h(a)
        for b in range(a + 1, n):
            c.cp(math.pi / 2 ** (b - a), b, a)
    return c


def test_loops_are_recovered():
    n, c = 6, sq.CircuitIR(6, 6)
    for layer in range(3):
        for q in range(n):
            c.ry(0.1 + 0.25 * q + layer, q)
        for q in range(n - 1):
            c.cx(q, q + 1)
    for q in range(n):
        c.measure(q, q)
    d = decompile(c)
    assert d.report["lines"] == 7 and d.report["operations"] == 39 and isinstance(d.body[0], Loop) and d.body[0].count == 3
    scope = {}
    exec(d.source(), scope)
    assert len(scope["c"]) == 39 and all(a.name == b.name and a.qubits == b.qubits and a.clbits == b.clbits and np.allclose(a.numeric_params(), b.numeric_params(), atol=1e-12) for a, b in zip(c, scope["c"]))
    assert d.source().count("for ") == 4


@pytest.mark.parametrize("seed", range(6))
def test_every_decompiled_circuit_is_the_same_circuit(seed):
    c = random_dynamic(seed, False) if seed % 2 else qft(3 + seed // 2)
    d = decompile(c)
    scope = {}
    exec(d.source(), scope)
    assert d.report["lines"] <= len(c) and [(i.name, i.qubits, i.condition) for i in scope["c"]] == [(i.name, i.qubits, i.condition) for i in c]
    if not seed % 2:
        assert np.allclose(scope["c"].unitary_matrix(), c.unitary_matrix(), atol=1e-10)


def test_decompiler_limits():
    with pytest.raises(FeatureNotAvailableError):
        decompile(sq.CircuitIR(1).unitary(np.eye(2), [0]))
    assert decompile(sq.CircuitIR(2)).report["lines"] == 0
