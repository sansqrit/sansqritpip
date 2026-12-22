"""Differential tests: legacy engines and the new reference simulator against independent NumPy (FP-06, V2-164)."""
import random

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from sansqrit.engine import QuantumEngine
from sansqrit.quantum import CircuitIR
from sansqrit.quantum.simulator import statevector_from_legacy_engine

G1 = ["H", "X", "Y", "Z", "S", "Sdg", "T", "Tdg", "SX"]
G1P = ["Rx", "Ry", "Rz", "Phase"]
G2 = ["CNOT", "CZ", "CY", "SWAP", "iSWAP", "CH"]
G2P = ["CRx", "CRy", "CRz", "CP", "RXX", "RYY", "RZZ", "RZX"]


def random_circuit(rng: random.Random, n: int, depth: int, clifford_only: bool = False):
    ops = []
    for _ in range(depth):
        k = rng.random()
        if clifford_only:
            g = rng.choice(["H", "S", "X", "Z", "CNOT", "CZ"])
            qs = rng.sample(range(n), 2 if g in {"CNOT", "CZ"} else 1)
            ops.append((g, tuple(qs), ()))
        elif k < 0.3:
            ops.append((rng.choice(G1), (rng.randrange(n),), ()))
        elif k < 0.55:
            ops.append((rng.choice(G1P), (rng.randrange(n),), (rng.uniform(-3, 3),)))
        elif k < 0.75:
            ops.append((rng.choice(G2), tuple(rng.sample(range(n), 2)), ()))
        elif k < 0.95 or n < 3:
            ops.append((rng.choice(G2P), tuple(rng.sample(range(n), 2)), (rng.uniform(-3, 3),)))
        else:
            ops.append(("Toffoli", tuple(rng.sample(range(n), 3)), ()))
    return ops


def dense_reference(n, ops):
    """Independent NumPy reference built from full Kronecker-expanded matrices."""
    from sansqrit.quantum.matrices import gate_matrix
    psi = np.zeros(2 ** n, dtype=complex); psi[0] = 1
    for name, qs, ps in ops:
        U = gate_matrix(name, ps, len(qs))
        k = len(qs)
        full = np.zeros((2 ** n, 2 ** n), dtype=complex)
        for col in range(2 ** n):
            sub = 0
            for j, q in enumerate(qs):
                sub |= ((col >> q) & 1) << (k - 1 - j)
            for row_sub in range(2 ** k):
                amp = U[row_sub, sub]
                if amp == 0:
                    continue
                row = col
                for j, q in enumerate(qs):
                    bit = (row_sub >> (k - 1 - j)) & 1
                    row = (row & ~(1 << q)) | (bit << q)
                full[row, col] += amp
        psi = full @ psi
    return psi


@pytest.mark.parametrize("seed", range(120))
def test_reference_and_sparse_match_kron_reference(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 5) if seed % 3 else rng.randint(2, 5)
    ops = random_circuit(rng, max(n, 2), rng.randint(1, 18))
    n = max(n, 2) if any(len(q) > 1 for _, q, _ in ops) else n
    if any(len(q) == 3 for _, q, _ in ops):
        n = max(n, 3)
    ref = dense_reference(n, ops)
    c = CircuitIR(n)
    e = QuantumEngine.create(n, backend="sparse")
    for name, qs, ps in ops:
        c.append(name, qs, ps)
        e.apply(name, *qs, params=ps)
    assert np.allclose(c.statevector(), ref, atol=1e-9)
    assert np.allclose(statevector_from_legacy_engine(e), ref, atol=1e-9)


@pytest.mark.parametrize("seed", range(60))
def test_mps_matches_reference(seed):
    rng = random.Random(1000 + seed)
    n = rng.randint(2, 6)
    ops = [o for o in random_circuit(rng, n, rng.randint(1, 15)) if len(o[1]) <= 2]
    c = CircuitIR(n)
    e = QuantumEngine.create(n, backend="mps")
    for name, qs, ps in ops:
        c.append(name, qs, ps)
        e.apply(name, *qs, params=ps)
    ref = c.probabilities()
    got = e.probabilities()
    keys = set(ref) | set(got)
    assert max(abs(ref.get(k, 0) - got.get(k, 0)) for k in keys) < 1e-8


@pytest.mark.parametrize("seed", range(60))
def test_stabilizer_matches_reference_on_clifford(seed):
    rng = random.Random(2000 + seed)
    n = rng.randint(2, 6)
    ops = random_circuit(rng, n, rng.randint(1, 20), clifford_only=True)
    c = CircuitIR(n)
    e = QuantumEngine.create(n, backend="stabilizer")
    for name, qs, ps in ops:
        c.append(name, qs, ps)
        e.apply(name, *qs, params=ps)
    ref = c.probabilities()
    got = e.probabilities()  # the 0.3 tableau engine estimates probabilities from 4096 samples
    assert set(got) <= {k for k, v in ref.items() if v > 1e-12}
    keys = set(ref) | set(got)
    assert max(abs(ref.get(k, 0) - got.get(k, 0)) for k in keys) < 0.05


@pytest.mark.parametrize("seed", range(30))
def test_density_matches_reference_noiseless(seed):
    rng = random.Random(3000 + seed)
    n = rng.randint(2, 4)
    ops = [o for o in random_circuit(rng, n, rng.randint(1, 10)) if len(o[1]) <= 2]
    c = CircuitIR(n)
    e = QuantumEngine.create(n, backend="density")
    for name, qs, ps in ops:
        c.append(name, qs, ps)
        e.apply(name, *qs, params=ps)
    ref = c.probabilities()
    got = e.probabilities()
    keys = set(ref) | set(got)
    assert max(abs(ref.get(k, 0) - got.get(k, 0)) for k in keys) < 1e-9


@settings(max_examples=40, deadline=None)
@given(st.lists(st.tuples(st.sampled_from(G1P), st.integers(0, 2), st.floats(-6, 6, allow_nan=False)), min_size=1, max_size=12))
def test_property_inverse_restores_zero_state(gates):
    c = CircuitIR(3)
    for g, q, t in gates:
        c.append(g, [q], [t])
        c.cx(q, (q + 1) % 3)
    back = c.compose(c.inverse()).statevector()
    assert abs(abs(back[0]) - 1) < 1e-9


@settings(max_examples=40, deadline=None)
@given(st.integers(1, 6), st.data())
def test_property_statevector_is_normalised(n, data):
    rng = random.Random(data.draw(st.integers(0, 10 ** 6)))
    ops = random_circuit(rng, max(n, 3), 10)
    m = max(n, 3)
    c = CircuitIR(m)
    for name, qs, ps in ops:
        c.append(name, qs, ps)
    assert abs(np.linalg.norm(c.statevector()) - 1) < 1e-9
