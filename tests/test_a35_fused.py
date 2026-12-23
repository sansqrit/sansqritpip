"""Prepared circuits give the same states as gate by gate, for every angle, and are prepared only once."""
import numpy as np
import pytest

from sansqrit import fused_a35
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.fused_a35 import Blocks, Transitions, block_study
from sansqrit.quantum.circuit_ir import CircuitIR


def layered(n, layers, seed, *, structure=0):
    kind, rng, c = np.random.default_rng(structure), np.random.default_rng(seed), CircuitIR(n)
    a = lambda: [float(rng.uniform(-6, 6))]
    for _ in range(layers):
        for q in range(n):
            c.append(["Rx", "Ry", "Rz", "Phase"][int(kind.integers(4))], [q], a())
            if kind.random() < 0.3:
                c.t(q)
        for q in range(n - 1):
            if kind.random() < 0.5:
                c.cx(q, q + 1)
            else:
                k = int(kind.integers(4))
                c.append(["RXX", "RYY", "RZZ", "CZ"][k], [q + 1, q], a() if k < 3 else [])
    return c.append("Toffoli", [0, 2, 1]).append("CP", [0, 1], [0.7])


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_blocks_give_the_same_state(width):
    for structure in range(4):
        run = Blocks(width=width)
        for seed in range(3):
            c = layered(6, 2, seed, structure=structure)
            assert np.allclose(run.state(c), c.statevector(), atol=1e-11)
            if seed == 0:
                first = run.prepared
        assert run.prepared == first and run.plans.stats["hits"] == 2
        assert all(len(q) <= max(width, 3) for q, _ in run.matrices(c))
    assert len(Blocks(width=4).plan(c).blocks) < len(c) / 3


def test_equal_blocks_anywhere_are_prepared_once():
    c = CircuitIR(12)
    for q in range(0, 12, 2):
        c.append("Ry", [q], [0.1 * q]).cx(q, q + 1).append("Rz", [q + 1], [0.3 * q])
    run = Blocks(width=2)
    assert np.allclose(run.state(c), c.statevector()) and run.prepared == 1
    assert run.state(CircuitIR(12, 0, c.instructions[:3])) is not None and run.prepared == 1  # also in another circuit


def test_version_and_number_type_belong_to_the_key(monkeypatch):
    c = layered(4, 1, 0)
    run = Blocks(policy="recent")
    run.state(c)
    key, count = run._shape(c.instructions), run.prepared
    monkeypatch.setattr(fused_a35, "VERSION", "sansqrit.blocks/2")
    assert run._shape(c.instructions) != key
    run.state(c)
    assert run.prepared == 2 * count  # nothing old was used
    single = Blocks(dtype=np.complex64)
    got = single.state(c)
    assert got.dtype == np.complex64 and np.allclose(got, c.statevector(), atol=1e-5) and single._shape(c.instructions) != run._shape(c.instructions)


def test_which_blocks_are_kept():
    circuits = [layered(6, 1, s, structure=s % 3) for s in range(9)]
    r = block_study(circuits, repeats=1)
    assert all(x["largest_difference"] < 1e-11 for x in r.values())
    assert r["recent"]["prepared_again"] == 0 and r["none"]["prepared_again"] == r["none"]["prepared"] > 2 * r["recent"]["prepared"] and r["none"]["bytes"] == 0
    tight = block_study(circuits, repeats=1, max_bytes=20_000)
    assert tight["value"]["bytes"] <= 20_000 and tight["recent"]["bytes"] <= 20_000 and tight["value"]["largest_difference"] < 1e-11


# ------------------------------------------------------------------ steps
def test_steps_between_basis_states():
    from scipy import sparse

    from sansqrit.quantum.simulator import circuit_unitary
    for seed in range(4):
        c = layered(5, 1, seed, structure=seed)
        t = Transitions.of(c, start=seed)
        want = circuit_unitary(c)[:, seed]
        got = np.zeros(32, complex)
        got[t.states[-1]] = t.state()
        assert np.allclose(got, want)
        # the same as products of sparse matrices with a vector
        v = np.zeros(32, complex)
        v[seed] = 1
        for x in c:
            v = sparse.csr_matrix(circuit_unitary(CircuitIR(5, 0, [x]))) @ v
        assert np.allclose(got, v)
        rng = np.random.default_rng(seed)
        rows = rng.uniform(-3, 3, (4, t.angles))
        many = t.state(rows)
        for row, amplitudes in zip(rows, many):
            angles = iter(row)
            d = CircuitIR(5)
            for x in c:
                d.append(x.name, x.qubits, [float(next(angles))] if x.name in fused_a35._TURNS else x.params)
            assert np.allclose(amplitudes, circuit_unitary(d)[t.states[-1], seed])


def test_size_of_the_graph():
    n = 40  # 2^40 states, but only two are reached
    ghz = CircuitIR(n).h(0)
    for q in range(n - 1):
        ghz.cx(q, q + 1)
    r = Transitions.of(ghz).report
    assert r["states"] == [1] + [2] * n and r["edges"] == 2 + 2 * (n - 1)
    grow = CircuitIR(20)
    for q in range(12):
        grow.h(q)
    t = Transitions.of(grow)
    assert t.report["states"] == [2**k for k in range(13)] and t.ways(5) == 1 and t.ways(1 << 15) == 0
    back = CircuitIR(1).h(0).h(0).h(0).h(0)
    t = Transitions.of(back)
    assert t.ways(0) == 8 and t.report["shared_steps"] == 2 and t.report["stored_edges"] < t.report["edges"]
    with pytest.raises(ResourceLimitExceeded):
        Transitions.of(grow, max_states=1000)
    for f in (lambda: Transitions.of(CircuitIR(1, 1).measure(0, 0)), lambda: Transitions.of(ghz).state([1.0]), lambda: Blocks(width=9), lambda: Blocks().state(CircuitIR(1, 1).measure(0, 0))):
        with pytest.raises(ValidationError):
            f()
