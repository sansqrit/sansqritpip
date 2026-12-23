"""SAT synthesis against exhaustive search, and weighted model counting against brute force and simulation."""
import itertools
from collections import deque

import numpy as np
import pytest

import sansqrit as sq
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.quantum.simulator import StatevectorSimulator
from sansqrit.sat_a24 import amplitude, run_bits, sat_synthesis, weighted_count


def distances(n, names):
    """Fewest gates for every function reachable from the identity, by breadth-first search over functions."""
    size = {"X": 1, "CNOT": 2, "Toffoli": 3}
    gates = [(c, t) for g in names for t in range(n) for c in itertools.combinations([q for q in range(n) if q != t], size[g] - 1)]
    first = tuple(range(1 << n))
    found, queue = {first: 0}, deque([first])
    while queue:
        f = queue.popleft()
        for c, t in gates:
            g = tuple(x ^ 1 << t if all(x >> q & 1 for q in c) else x for x in f)
            if g not in found:
                found[g] = found[f] + 1
                queue.append(g)
    return found


@pytest.mark.parametrize("n,names,count", [(2, ("X", "CNOT"), 24), (3, ("CNOT",), 12), (3, ("X", "CNOT", "Toffoli"), 4)])
def test_the_fewest_gates_match_exhaustive_search(n, names, count):
    pytest.importorskip("ortools")
    best = distances(n, names)
    functions = sorted(f for f in best if best[f] <= 6)
    chosen = [functions[k] for k in np.random.default_rng(n).permutation(len(functions))[:count]]
    for f in chosen:
        c, r = sat_synthesis(f, gates=names)
        assert len(c) == best[f] == r["gates"] and r["proved_minimal"] and [run_bits(c, x) for x in range(1 << n)] == list(f)
        assert [s["answer"] for s in r["solves"][:-1]] == ["INFEASIBLE"] * best[f]


def test_swap_depth_and_connectivity():
    pytest.importorskip("ortools")
    double = [sum((x >> q & 1) << (q ^ 1) for q in range(4)) for x in range(16)]  # two swaps side by side
    c, r = sat_synthesis(double, gates=("CNOT",), minimise="depth")
    assert r["depth"] == 3 and len(c) == 6
    far = [x ^ (x & 1) << 2 for x in range(8)]  # CNOT from qubit 0 to qubit 2
    assert sat_synthesis(far, gates=("CNOT",))[1]["gates"] == 1
    c, r = sat_synthesis(far, gates=("CNOT",), connectivity=[(0, 1), (1, 2)])
    assert r["gates"] == 4 and all(set(i.qubits) in ({0, 1}, {1, 2}) for i in c)
    assert np.allclose(np.abs(c.unitary_matrix())[far, range(8)], 1)


def test_synthesis_limits():
    pytest.importorskip("ortools")
    for bad in (lambda: sat_synthesis([0, 0]), lambda: sat_synthesis([0, 1, 2]), lambda: sat_synthesis([1, 0], gates=("CNOT",)), lambda: sat_synthesis([1, 0], gates=("H",)),
                lambda: sat_synthesis([1, 0], minimise="time")):
        with pytest.raises(ValidationError):
            bad()
    swap = [0, 2, 1, 3]
    with pytest.raises(ResourceLimitExceeded, match="proved"):
        sat_synthesis(swap, max_size=2)
    with pytest.raises(ResourceLimitExceeded):
        sat_synthesis(range(32))


def test_weighted_count_against_all_assignments():
    rng = np.random.default_rng(0)
    for _ in range(60):
        n = int(rng.integers(1, 9))
        clauses = [[int(v) * int(rng.choice([-1, 1])) for v in rng.integers(1, n + 1, int(rng.integers(1, 4)))] for _ in range(int(rng.integers(0, 12)))]
        w = {v: tuple(rng.normal(size=2) + 1j * rng.normal(size=2)) for v in range(1, n + 1)}
        want = 0
        for bits in itertools.product([True, False], repeat=n):
            if all(any(bits[abs(x) - 1] == (x > 0) for x in c) for c in clauses):
                want += np.prod([w[v + 1][0 if b else 1] for v, b in enumerate(bits)])
        assert weighted_count(clauses, w)[0] == pytest.approx(want, abs=1e-9)
    assert weighted_count([[]], {1: (1, 1)})[0] == 0 and weighted_count([], {1: (2, 3), 2: (1, 1)})[0] == 10
    with pytest.raises(ValidationError):
        weighted_count([[2]], {1: (1, 1)})


def test_amplitudes_match_the_simulator():
    rng = np.random.default_rng(1)
    for _ in range(15):
        n, c = 4, sq.CircuitIR(4, global_phase=0.4)
        for _ in range(22):
            q = [int(x) for x in rng.permutation(n)]
            k = int(rng.integers(13))
            name = ("H", "H", "T", "S", "X", "Y", "Tdg", "CNOT", "CNOT", "CZ", "SWAP", "Toffoli", "CCZ")[k]
            c.append(name, q[:1 if k < 7 else 2 if k < 11 else 3])
        c.rz(0.3, 0).cp(0.9, 1, 2)
        state = StatevectorSimulator().statevector(c)
        for out in (0, 5, 15):
            assert amplitude(c, out)[0] == pytest.approx(state[out], abs=1e-10)


def test_a_wide_circuit_with_simple_structure():
    """40 qubits: a chain whose amplitude is known in closed form."""
    n = 40
    c = sq.CircuitIR(n).h(0)
    for q in range(n - 1):
        c.cx(q, q + 1).t(q + 1)
    value, r = amplitude(c, 2 ** n - 1)
    assert value == pytest.approx(np.sqrt(0.5) * np.exp(1j * np.pi / 4 * (n - 1))) and r["variables"] > n and amplitude(c, 1)[0] == 0
    with pytest.raises(FeatureNotAvailableError):
        amplitude(sq.CircuitIR(1, 1).measure(0, 0), 0)
    with pytest.raises(FeatureNotAvailableError):
        amplitude(sq.CircuitIR(1).rx(0.2, 0), 0)
    with pytest.raises(ResourceLimitExceeded):
        weighted_count([[a, b] for a in range(1, 12) for b in range(a + 1, 12)], {v: (1, 1) for v in range(1, 12)}, max_decisions=2)
