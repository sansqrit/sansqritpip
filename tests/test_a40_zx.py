"""AR-012: ZX diagrams, simplification and the way back to a circuit."""
import numpy as np
import pytest
from a40_circuits import cuccaro, distance, random_circuit

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.quantum import CircuitIR, Parameter
from sansqrit.quantum.simulator import circuit_unitary
from sansqrit.zx_a40 import ZXGraph, costs, zx_equal, zx_optimize


def test_diagram_simplification_and_extraction_are_exact():
    rng = np.random.default_rng(5)
    a, b = Parameter("a"), Parameter("b")
    values = {a: 0.37, b: -1.21}
    for t in range(90):
        n = int(rng.integers(1, 4))
        params = [a, b] if t % 2 else None
        c = random_circuit(rng, n, int(rng.integers(1, 9)), params, kinds=5 if t % 3 else 2)
        u = circuit_unitary(c.bind(values) if params else c)
        g = ZXGraph.of(c)
        if len(g.phase) <= 14:
            assert distance(u, g.matrix(values)) < 1e-9
        g.simplify()
        if len(g.phase) <= 16:
            assert distance(u, g.matrix(values)) < 1e-9
        d = g.to_circuit()
        assert distance(u, circuit_unitary(d.bind(values) if d.parameters else d)) < 1e-9


def test_extraction_of_larger_circuits():
    rng = np.random.default_rng(6)
    for t in range(24):
        n = int(rng.integers(3, 7))
        c = random_circuit(rng, n, int(rng.integers(20, 90)), kinds=[2, 3, 5][t % 3])
        g = ZXGraph.of(c)
        g.simplify(gadgets=bool(t % 4))
        assert distance(circuit_unitary(c), circuit_unitary(g.to_circuit())) < 1e-9


@pytest.mark.parametrize("goal", ["non_clifford", "two_qubit", "gates", "depth"])
def test_optimize_never_makes_the_goal_worse(goal):
    c = cuccaro(2)
    r = zx_optimize(c, goal=goal)
    assert r.proof.status == "equal"
    assert distance(circuit_unitary(c), circuit_unitary(r.circuit)) < 1e-9
    assert costs(r.circuit)[goal] <= r.before[goal]
    assert r.seconds >= 0 and r.sizes


def test_t_gates_are_saved():
    r = zx_optimize(cuccaro(4))
    assert costs(r.circuit)["non_clifford"] < r.before["non_clifford"]


def test_equality():
    c = cuccaro(3)
    assert zx_equal(c, c.copy()).status == "equal"
    assert zx_equal(c, c.copy().cz(0, 1)).status != "equal"


@pytest.mark.parametrize("call, error", [
    (lambda: zx_optimize(CircuitIR(1).h(0), goal="speed"), ValidationError),
    (lambda: zx_equal(CircuitIR(1), CircuitIR(2)), ValidationError),
    (lambda: ZXGraph.of(CircuitIR(1, 1).measure(0, 0)), FeatureNotAvailableError),
    (lambda: ZXGraph.of(cuccaro(3)).simplify(max_steps=0), ResourceLimitExceeded),
    (lambda: ZXGraph.of(cuccaro(3)).matrix(max_spiders=2), ResourceLimitExceeded),
])
def test_wrong_inputs_and_limits(call, error):
    with pytest.raises(error):
        call()
