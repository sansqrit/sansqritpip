"""Branches and loops: the compiled block graph against the source interpreter, closed forms, sampling and Qiskit."""
import math

import numpy as np
import pytest

from sansqrit.compiler import CompilerTarget
from sansqrit.controlflow_a23 import (Block, Branch, CompiledProgram, Condition, Count, FlowGraph, For, If, Jump, Program, Stop, While, bit, compile_program,
                                      execute_graph, interpret, lower, program_from_qasm3, program_to_qiskit, register_equals)
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.quantum import CircuitIR

LINE = CompilerTarget(coupling=((0, 1), (1, 2)), basis=frozenset({"H", "CNOT", "U3", "Phase", "X", "Rz", "Ry", "Rx"}), name="line3")


def bell_reset():
    """Make a Bell pair, measure one half, correct the other by branch, then reset and reuse the measured qubit."""
    p = Program(3, 2)
    p.h(0).cx(0, 2).measure(0, 0)
    with p.if_(bit(0)):
        p.x(2).reset(0)
        p.ry(0.7, 0)
    with p.else_():
        p.h(1).cx(1, 2)
    p.measure(2, 1)
    return p


def until_success(limit=40, angle=1.1):
    """Repeat a preparation until the flag reads 0."""
    p = Program(2, 1)
    p.ry(angle, 0).cx(0, 1).measure(1, 0)
    with p.while_(bit(0), max_iterations=limit):
        p.reset(0).reset(1)
        p.ry(angle, 0).cx(0, 1).measure(1, 0)
    p.h(0)
    return p


def counted():
    """A loop whose angle depends on the pass, with a branch inside."""
    p = Program(3, 3)
    with p.for_([0, 1, 2]) as k:
        p.ry(0.4 * k + 0.3, 0).cx(0, 2).measure(2, 1)
        with p.if_(bit(1) & ~bit(0)):
            p.rz(k * 0.5, 0).h(0)
        with p.else_():
            p.x(1, condition=(1, 1))
    p.measure([0, 1], [0, 2])
    return p


def nested():
    p = Program(3, 3)
    with p.for_(range(2)) as j:
        p.h(0).measure(0, 0)
        with p.while_(bit(0) | register_equals([1, 2], 3), max_iterations=6):
            p.rx(0.5 + j, 0).cx(0, 1).measure([0, 1], [0, 1])
            with p.for_([0.25, 0.75]) as k:
                p.ry(k * 1.5, 2)
            with p.if_(bit(1)):
                p.measure(2, 2)
    return p


FIXTURES = {f.__name__: f for f in (bell_reset, until_success, counted, nested)}


@pytest.mark.parametrize("name", FIXTURES)
@pytest.mark.parametrize("target", [None, LINE])
@pytest.mark.parametrize("optimize", [True, False])
def test_compiled_graph_agrees_with_the_interpreter(name, target, optimize):
    p = FIXTURES[name]()
    if target is LINE and p.n_qubits == 2:
        target = CompilerTarget(coupling=((0, 1),), basis=LINE.basis, name="line2")
    r = compile_program(p, target=target, optimize=optimize, verify=True)
    assert isinstance(r, CompiledProgram) and r.report["verification"].startswith("interpreter and graph agree")
    a, b = interpret(p), execute_graph(r.graph)
    assert a.distance(b) < 1e-10 and math.isclose(sum(a.probabilities().values()) + a.unfinished_probability, 1, abs_tol=1e-10)
    if target is not None:
        for block in r.graph.blocks:
            for i in block.section:
                assert not i.is_gate or i.name in target.basis
                assert len(i.qubits) < 2 or not i.is_gate or tuple(sorted(i.qubits)) in target.coupling


def test_repeat_until_success_matches_the_closed_form():
    """Each pass fails with p = sin^2(angle/2), so after the first try and n more a share p^(n+1) is unfinished."""
    p1 = math.sin(0.55) ** 2
    for limit in (1, 3, 10):
        r = execute_graph(compile_program(until_success(limit)).graph)
        assert r.unfinished_probability == pytest.approx(p1 ** (limit + 1), rel=1e-9)
        assert r.probabilities() == {"0": pytest.approx(1 - p1 ** (limit + 1))}
        # success leaves |00>, then H: qubit 0 in |+>, qubit 1 in |0>
        rho = r.finished[(0,)] / r.finished[(0,)].trace()
        want = np.zeros((4, 4))
        want[:2, :2] = 0.5
        assert np.allclose(rho, want)


def test_branches_keep_their_meaning_in_the_bell_program():
    """With the correction qubit 2 ends in 0 on the yes path; without it the result is mixed by the H and CNOT."""
    got = execute_graph(compile_program(bell_reset(), target=LINE).graph).probabilities()
    assert got == {"00": pytest.approx(0.25), "10": pytest.approx(0.25), "01": pytest.approx(0.5)}


def test_known_bits_remove_dead_code_only():
    p = Program(2, 3)
    p.h(0)
    with p.if_(bit(2)):           # bit 2 is never written, so it is 0
        p.x(1)
    with p.while_(bit(2), max_iterations=5):
        p.x(0)
    p.x(1, condition=(1, 1)).measure(0, 0)
    with p.if_(bit(0)):
        with p.if_(bit(0)):       # already decided by the outer branch
            p.x(1)
        with p.else_():
            p.h(1)
    with p.while_(bit(0), max_iterations=3):
        p.x(0).measure(0, 0)
    with p.if_(bit(0)):           # a finished loop leaves bit 0 at 0
        p.y(1)
    r = compile_program(p, verify=True)
    assert (r.report["branches_removed"], r.report["loops_removed"], r.report["conditions_decided"]) == (3, 1, 1)
    # a measurement inside the loop makes the bit unknown again at the loop head
    q = Program(1, 1)
    with q.for_(range(2)):
        with q.if_(bit(0)):
            q.x(0)
        q.h(0).measure(0, 0)
    s = compile_program(q, verify=True)
    assert s.report["branches_removed"] == 0


def random_program(rng, depth=0, p=None):
    p = p or Program(3, 3)
    for _ in range(int(rng.integers(2, 5))):
        kind = rng.integers(0, 8) if depth < 3 else rng.integers(0, 5)
        a, b = (int(x) for x in rng.permutation(3)[:2])
        c1 = register_equals([a, b], int(rng.integers(0, 4))) if rng.random() < 0.4 else bit(a, int(rng.integers(0, 2)))
        c = [c1, ~c1, c1 | bit(b), c1 & ~bit(b)][rng.integers(0, 4)] if rng.random() < 0.5 else c1
        if kind == 0:
            p.h(a).cx(a, b)
        elif kind == 1:
            p.ry(float(rng.normal()), a).rz(float(rng.normal()), a)
        elif kind == 2:
            p.measure(a, b)
        elif kind == 3:
            p.reset(a)
        elif kind == 4:
            p.x(a, condition=(b, int(rng.integers(0, 2))))
        elif kind == 5:
            with p.if_(c):
                random_program(rng, depth + 1, p)
            if rng.random() < 0.5:
                with p.else_():
                    random_program(rng, depth + 1, p)
        elif kind == 6:
            with p.while_(c, max_iterations=int(rng.integers(1, 4))):
                random_program(rng, depth + 1, p)
        else:
            with p.for_(rng.integers(-3, 4, size=int(rng.integers(0, 4)))) as k:
                p.rx(0.3 * k, a)
                random_program(rng, depth + 1, p)
    return p


def test_random_programs_compile_and_survive_qasm():
    seen = {"while": 0, "for": 0, "else": 0}
    for seed in range(60):
        p = random_program(np.random.default_rng(seed))
        compile_program(p, target=LINE if seed % 2 else None, verify=True)
        text = p.to_qasm3()
        for word in seen:
            seen[word] += word in text
        assert interpret(program_from_qasm3(text)).distance(interpret(p)) < 1e-10, text
    assert min(seen.values()) > 10


def test_verification_notices_a_wrong_compiler(monkeypatch):
    import sansqrit.controlflow_a23 as cf
    real = cf._fold

    def swapped(body, known, report):
        out, k = real(body, known, report)
        return [If(n.condition, n.otherwise, n.then) if isinstance(n, If) else n for n in out], k
    monkeypatch.setattr(cf, "_fold", swapped)
    with pytest.raises(ValidationError, match="differs from its source"):
        compile_program(bell_reset(), verify=True)


@pytest.mark.parametrize("name", FIXTURES)
def test_sampling_agrees_with_exact_probabilities(name):
    p = FIXTURES[name]()
    g, shots = lower(p), 3000
    exact = interpret(p)
    want = {**exact.probabilities(), "unfinished": exact.unfinished_probability}
    got = g.run(shots, seed=5)
    assert set(got) <= {k for k, v in want.items() if v > 0}
    for k, v in want.items():
        assert abs(got.get(k, 0) / shots - v) <= 5 * math.sqrt(v * (1 - v) / shots) + 1e-9
    assert got == g.run(shots, seed=5)


def test_graph_structure_and_checks():
    g = lower(nested())
    assert len(g.loop_heads()) == 3 and g.check() is g
    c = CircuitIR(1, 1)
    for blocks, counters in [([], 0), ([Block(c, Jump(4))], 0), ([Block(c, Jump(0))], 0), ([Block(c, Stop()), Block(c, Stop())], 0),
                             ([Block(c, Branch(bit(3), 1, 1)), Block(c, Stop())], 0), ([Block(c, Count(0, 2, None, 0, 1)), Block(c, Stop())], 0),
                             ([Block(CircuitIR(2, 1), Stop())], 0)]:
        with pytest.raises(ValidationError):
            FlowGraph(1, 1, blocks, counters).check()


def test_flat_circuits_and_refusals():
    p = Program(2, 1)
    p.h(0).measure(0, 0)
    with p.for_([0.1, 0.2]) as k:
        p.ry(k, 1)
    with p.if_(bit(0)):
        p.x(1)
    with p.else_():
        p.z(1)
    flat = p.to_circuit()
    assert [i.condition for i in flat] == [None, None, None, None, (0, 1), (0, 0)]
    assert interpret(Program.from_circuit(flat)).distance(interpret(p)) < 1e-12
    for bad in (until_success(), bell_reset()):
        with pytest.raises(FeatureNotAvailableError):
            bad.to_circuit()
    q = Program(2, 1)
    with pytest.raises(ValidationError):
        q.if_(bit(1))
    with pytest.raises(ValidationError):
        with q.else_():
            pass
    with pytest.raises(ValidationError):
        q.while_(bit(0), max_iterations=0)
    with pytest.raises(ValidationError):
        if bit(0):  # Python's own "if" would silently pick a side
            pass
    with pytest.raises(ValidationError):
        register_equals([0, 1], 4)
    with pytest.raises(ValidationError):
        Condition("xor", args=(bit(0), bit(0)))
    from sansqrit.quantum import Parameter
    q.rx(Parameter("free"), 0)
    for f in (interpret, compile_program, Program.to_qasm3):
        with pytest.raises(ValidationError, match="free parameter"):
            f(q)
    with pytest.raises(ResourceLimitExceeded):
        interpret(Program(7, 1))


@pytest.mark.parametrize("body", [
    "while (c[0]) { break; }", "switch (c) { case 0 { x q[0]; } }", "for float f in {0.5} { x q[0]; }", "for int k in {1} { for int k in {2} { x q[0]; } }", "else { x q[0]; }",
    "if (c[5]) { x q[0]; }", "if (c[0] < 1) { x q[0]; }", "if c[0] { x q[0]; }", "x q[0];\nbit[2] d;", "// sansqrit max_iterations=4\nx q[0];", "if (c == 9) { x q[0]; }",
    "def f() { x q[0]; }", "if (c[0]) { x q[0];"])
def test_unsupported_qasm_is_refused(body):
    with pytest.raises((ValidationError, FeatureNotAvailableError)):
        program_from_qasm3('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nbit[2] c;\n' + body)


def test_foreign_qasm_forms():
    p = program_from_qasm3("""OPENQASM 3;
include "stdgates.inc";
qubit[2] q; bit[1] a; bit[2] b;
h q; b = measure q;            // two bits at once
while (b != 0) { h q; b = measure q; }
for uint i in [0:2:4] { rx(i * pi / 8) q[0]; }
if (!(b == 3) && a == 0) x q[1]; else z q[1];
a[0] = measure q[1];
""", max_iterations=60)
    kinds = [type(n) for n in p.body]
    assert kinds == [CircuitIR, While, For, If, CircuitIR] and p.body[2].values == (0, 2, 4) and p.body[1].max_iterations == 60
    r = interpret(p)
    assert r.probabilities() == {"001": pytest.approx(1)} and r.unfinished_probability < 1e-7


@pytest.mark.parametrize("name", FIXTURES)
def test_qiskit_runs_the_exported_program_with_the_same_result(name):
    """Aer executes the program; its counts must fit the exact distribution.

    The text goes through Qiskit's own OpenQASM 3 reader where that reader accepts it: 0.6 knows neither && nor ||.
    """
    pytest.importorskip("qiskit_qasm3_import")
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import qasm3, transpile
    p = FIXTURES[name]()
    if name == "until_success":
        p = until_success(200)
    if name == "nested":  # Aer has no bound on while, so give the loop room to end
        for node in p.body[0].body:
            if isinstance(node, While):
                node.max_iterations = 400
    exact = interpret(p)
    assert exact.unfinished_probability < 1e-9
    want, shots = exact.probabilities(), 20000
    sim = aer.AerSimulator(seed_simulator=11)
    compiled = compile_program(p).program
    circuits = [program_to_qiskit(p), program_to_qiskit(compiled)]
    if "&&" not in p.to_qasm3() and "||" not in p.to_qasm3():
        circuits += [qasm3.loads(p.to_qasm3()), qasm3.loads(compiled.to_qasm3())]
    assert len(circuits) == (4 if name in {"bell_reset", "until_success"} else 2)
    for qc in circuits:
        got = sim.run(transpile(qc, sim, optimization_level=0), shots=shots).result().get_counts()
        assert set(got) <= {k for k, v in want.items() if v > 1e-9}
        for k, v in want.items():
            assert abs(got.get(k, 0) / shots - v) <= 5 * math.sqrt(v * (1 - v) / shots) + 1e-9
