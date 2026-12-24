"""AR-013: ZH diagrams and amplitudes."""
import random

import numpy as np
import pytest
from a40_circuits import random_circuit

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.quantum import CircuitIR, Parameter
from sansqrit.quantum.simulator import circuit_unitary
from sansqrit.zh_a40 import ZHDiagram


def layered(n, depth, seed=0):
    r = random.Random(seed)
    c = CircuitIR(n)
    for q in range(n):
        c.h(q)
    for _ in range(depth):
        q = r.sample(range(n), 3)
        k = r.choice("HCZT")
        {"H": lambda: c.h(q[0]), "C": lambda: c.ccx(*q), "Z": lambda: c.ccz(*q), "T": lambda: c.t(q[0])}[k]()
    for q in range(n):
        c.h(q)
    return c


def test_diagrams_and_amplitudes_equal_the_matrix():
    rng = np.random.default_rng(6)
    for t in range(60):
        n = int(rng.integers(1, 4))
        c = random_circuit(rng, n, int(rng.integers(1, 8)), kinds=5 if t % 3 else 3)
        c.global_phase = float(rng.uniform(-3, 3))
        u = circuit_unitary(c)
        d = ZHDiagram.of(c)
        if len(d.at) <= 15:
            assert abs(u - d.matrix()).max() < 1e-9
        v = np.array([[d.amplitude(y, x) for x in range(1 << n)] for y in range(1 << n)])
        assert abs(u - v).max() < 1e-9
        d.simplify()
        if len(d.at) <= 18:
            assert abs(u - d.matrix()).max() < 1e-9


@pytest.mark.parametrize("n, depth", [(12, 60), (16, 80)])
def test_amplitude_equals_the_statevector(n, depth):
    c = layered(n, depth)
    r = ZHDiagram.of(c).contract(0, seconds=60)
    assert abs(r.value - c.statevector()[0]) < 1e-9 and r.cases >= 1


def test_toffoli_is_one_box():
    assert ZHDiagram.of(CircuitIR(3).ccz(0, 1, 2)).counts() != ZHDiagram.of(CircuitIR(3)).counts()


@pytest.mark.parametrize("call, error", [
    (lambda: ZHDiagram.of(CircuitIR(1).rz(Parameter("a"), 0)), FeatureNotAvailableError),
    (lambda: ZHDiagram.of(CircuitIR(1, 1).measure(0, 0)), FeatureNotAvailableError),
    (lambda: ZHDiagram.of(CircuitIR(2)).amplitude("000"), ValidationError),
    (lambda: ZHDiagram.of(CircuitIR(2)).amplitude("ab"), ValidationError),
    (lambda: ZHDiagram.of(CircuitIR(2)).amplitude(4), ValidationError),
    (lambda: ZHDiagram.of(layered(8, 30)).matrix(max_spiders=2), ResourceLimitExceeded),
    (lambda: ZHDiagram.of(layered(20, 100)).contract(0, max_cases=1), ResourceLimitExceeded),
    (lambda: ZHDiagram.of(layered(20, 100)).contract(0, seconds=0.0), ResourceLimitExceeded),
])
def test_wrong_inputs_and_limits(call, error):
    with pytest.raises(error):
        call()
