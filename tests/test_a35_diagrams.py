"""Decision diagrams against the state vector; sizes against what theory says and against MQT's package where it is installed."""
import math

import numpy as np
import pytest

from sansqrit.diagrams_a35 import StateDiagram, TensorDiagrams, compare_growth, run_diagram, tensor_run
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.simulator import circuit_unitary


def random_circuit(n, gates, seed, clifford=False):
    rng, c = np.random.default_rng(seed), CircuitIR(n)
    for _ in range(gates):
        q = [int(x) for x in rng.permutation(n)[:min(3, n)]]
        kind = int(rng.integers(6 if clifford else 10))
        if kind == 0:
            c.h(q[0])
        elif kind == 1:
            c.s(q[0])
        elif kind == 2 and n > 1:
            c.cx(q[0], q[1])
        elif kind == 3 and n > 1:
            c.append("CZ", q[:2])
        elif kind == 4:
            c.append("Y", [q[0]])
        elif kind == 5 and n > 1:
            c.append("SWAP", q[:2])
        elif kind == 6:
            c.t(q[0])
        elif kind == 7:
            c.append("Ry", [q[0]], [float(rng.uniform(0, 6))])
        elif kind == 8 and n > 2:
            c.append("Toffoli", q)
        else:
            c.append("Rz", [q[0]], [float(rng.uniform(0, 6))])
    return c


@pytest.mark.parametrize("labels", ["numbers", "pauli", "none"])
@pytest.mark.parametrize("seed", range(8))
def test_same_state_as_the_vector(labels, seed):
    n = 1 + seed % 6
    c = random_circuit(n, 30, seed, clifford=seed % 2 == 0)
    want = circuit_unitary(c)[:, 0]
    d = run_diagram(c, labels=labels, order=np.random.default_rng(seed).permutation(n))
    assert np.allclose(d.vector(), want, atol=1e-9) and d.norm() == pytest.approx(1)
    assert d.amplitude(0) == pytest.approx(want[0], abs=1e-9) and d.amplitude("1" * n) == pytest.approx(want[-1], abs=1e-9)
    size = d.nodes
    d.compact()
    assert d.nodes == size and np.allclose(d.vector(), want, atol=1e-9)
    d.apply([[0, 1], [1, 0]], [0]).apply([[0, 1], [1, 0]], [0])
    assert np.allclose(d.vector(), want, atol=1e-9) and d.nodes == size


@pytest.mark.parametrize("seed", range(12))
def test_stabilizer_states_need_one_node_per_qubit(seed):
    n = 3 + seed % 5
    c = random_circuit(n, 60, 100 + seed, clifford=True)
    d = run_diagram(c, labels="pauli")
    assert d.widths() == [1] * n and np.allclose(d.vector(), circuit_unitary(c)[:, 0], atol=1e-9)


def test_where_pauli_labels_pay():
    n = 10  # a graph state on a grid of 5 x 2 with long links
    c = CircuitIR(n)
    for q in range(n):
        c.h(q)
    for q in range(5):
        c.append("CZ", [q, q + 5])
    pauli, numbers, none = (run_diagram(c, labels=k) for k in ("pauli", "numbers", "none"))
    assert pauli.nodes == n + 1 and numbers.nodes > 32 and none.nodes >= numbers.nodes and pauli.peak == n + 1
    # without labels the two end values +a and -a are two nodes; a uniform state is a single path
    flat = CircuitIR(6)
    for q in range(6):
        flat.h(q)
    assert run_diagram(flat, labels="none").nodes == 7


def test_a_new_order_while_the_circuit_runs():
    n = 12  # pairs of far qubits: exponential in the given order, linear in the right one
    c = CircuitIR(n)
    for q in range(n // 2):
        c.append("Ry", [q], [0.3 + 0.1 * q]).cx(q, q + n // 2)
    plain, sorted_ = run_diagram(c), run_diagram(c, reorder=1.2)
    assert plain.nodes > 100 and sorted_.sift().nodes <= 3 * n // 2 + 1 and sorted_.swaps > 0 and sorted_.order != list(range(n))
    assert np.allclose(sorted_.vector(), plain.vector(), atol=1e-9)
    before = plain.vector()
    for labels in ("numbers", "pauli", "none"):
        d = run_diagram(c, labels=labels)
        d.swap(3).swap(7).swap(4)
        assert np.allclose(d.vector(), before, atol=1e-9)
        assert d.sift(reach=2).nodes <= run_diagram(c, labels=labels).nodes and np.allclose(d.vector(), before, atol=1e-9)
    with pytest.raises(ValidationError):
        plain.swap(n - 1)


def test_samples():
    c = random_circuit(4, 25, 3)
    p = abs(circuit_unitary(c)[:, 0]) ** 2
    for labels in ("numbers", "pauli", "none"):
        counts = run_diagram(c, labels=labels).sample(40_000, seed=1)
        assert sum(counts.values()) == 40_000
        got = np.array([counts.get(format(k, "04b"), 0) for k in range(16)]) / 40_000
        assert (abs(got - p) < 5 * np.sqrt(p * (1 - p) / 40_000) + 1e-9).all()
    big = CircuitIR(60).h(0)
    for q in range(59):
        big.cx(q, q + 1)
    d = run_diagram(big)
    assert set(d.sample(100, seed=2)) == {"0" * 60, "1" * 60} and abs(d.amplitude("1" * 60)) == pytest.approx(math.sqrt(0.5))


def test_limits_of_diagrams():
    with pytest.raises(ResourceLimitExceeded):
        run_diagram(random_circuit(8, 80, 5), max_nodes=20)
    with pytest.raises(ResourceLimitExceeded):
        StateDiagram(30).vector()
    for f in (lambda: StateDiagram(2, labels="x"), lambda: StateDiagram(2, order=[0, 0]), lambda: StateDiagram(2).apply(np.eye(2), [0, 1]), lambda: run_diagram(CircuitIR(1, 1).measure(0, 0)), lambda: StateDiagram(2).amplitude(4)):
        with pytest.raises(ValidationError):
            f()


# ------------------------------------------------------------------ tensors
def test_tensor_diagrams_against_einsum():
    rng = np.random.default_rng(7)
    d = TensorDiagrams("abcdef")
    a, b = rng.normal(size=(2, 2, 2)), rng.normal(size=(2, 2, 2)) + 1j
    b[1] = b[0]  # does not depend on its first index
    x, y = d.of(a, "cab"), d.of(b, "dbe")
    assert np.allclose(d.dense(x, "cab"), a) and np.allclose(d.dense(y, "bde"), b.transpose(1, 0, 2)) and d.size(y) == 3
    for over, out in (("", "abcde"), ("b", "acde"), ("bd", "ace"), ("abcde", "")):
        got = d.contract(x, y, over)
        want = np.einsum(f"cab,dbe->{out}", a, b)
        assert np.allclose(d.dense(got, out), want)
    assert np.allclose(d.dense(d.add(x, x), "abc"), 2 * a.transpose(1, 2, 0)) and d.add(x, (-x[0], x[1]))[0] == 0
    # an index that neither tensor has counts twice when it is summed
    assert d.contract(d.of(1.0, ""), d.of(2.0, ""), "f")[0] == 4
    assert d.at(x, {"a": 1, "b": 0, "c": 1}) == pytest.approx(a[1, 1, 0])


@pytest.mark.parametrize("schedule", ["small", "time"])
def test_circuits_as_tensor_diagrams(schedule):
    for seed in range(5):
        c = random_circuit(5, 25, 50 + seed)
        want = circuit_unitary(c)[:, 0]
        r = tensor_run(c, schedule=schedule)
        assert np.allclose(r["vector"](), want, atol=1e-9) and r["peak_nodes"] >= r["nodes"]
        assert tensor_run(c, output=9, schedule=schedule)["amplitude"] == pytest.approx(want[9], abs=1e-9)
    with pytest.raises(ValidationError):
        tensor_run(CircuitIR(1), output=2)


# ------------------------------------------------------------------ comparison
def test_growth_in_seven_forms():
    ghz = CircuitIR(8).h(0)
    for q in range(7):
        ghz.cx(q, q + 1)
    r = compare_growth(ghz)
    assert len(r["rows"]) == 8 and max(r["difference"].values()) < 1e-9 and r["peak"]["sparse"] == 48 and r["rows"][-1]["largest_rank"] == 2 and r["peak"]["train"] < r["peak"]["dense"]
    wild = compare_growth(random_circuit(8, 120, 9), every=30)
    assert max(wild["difference"].values()) < 1e-8 and wild["peak"]["diagram_numbers"] > wild["peak"]["dense"]  # no gain for a random state
    full = compare_growth(random_circuit(8, 120, 9), max_nodes=30, every=60)
    assert math.isinf(full["peak"]["diagram_numbers"])


def test_node_counts_of_ddsim():
    ir = pytest.importorskip("mqt.core.ir")
    from mqt.core import dd
    for seed in range(4):
        c, rng = CircuitIR(6), np.random.default_rng(seed)
        for _ in range(30):
            a, b = (int(q) for q in rng.permutation(6)[:2])
            [c.h, c.t, c.s][int(rng.integers(3))](a)
            c.cx(a, b)
        p = dd.DDPackage(6)
        other, mine = dd.simulate(ir.QuantumComputation.from_qasm_str(c.to_qasm2()), p.zero_state(6), p), run_diagram(c)
        assert np.allclose(np.array(other.get_vector()), mine.vector(), atol=1e-8)
        assert abs(other.size() - mine.nodes) <= 1  # both are canonical; one more node if a subtree is zero in one count
