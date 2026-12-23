"""Derivatives of ordinary, complex and quantum calculations against differences, the shift rule and dense matrices."""
import math

import numpy as np
import pytest

from sansqrit import autodiff_a28 as ad
from sansqrit.autodiff_a28 import Var, check_gradient, gradient, minimise, overlaps, probabilities, pullback, quantum, shift_rule
from sansqrit.errors import ValidationError
from sansqrit.learn_a24 import Model, Turn, convolutional, recurrent, reuploading

rng = np.random.default_rng(0)
A, B, V = rng.normal(size=(3, 4)), rng.normal(size=(4, 2)), rng.normal(size=4)
C = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))


@pytest.mark.parametrize("f,inputs", [
    (lambda a, b: ad.tanh(a @ b).sum(), (A, B)),
    (lambda a, v: ((a * v - 2) ** 2 / (1 + v ** 2)).mean(), (A, V)),  # broadcasting
    (lambda a: ad.log(ad.exp(a).sum(1)).sum(), (A,)),
    (lambda a: (ad.sigmoid(a) * ad.softplus(a) + ad.sin(a) * ad.cos(a)).sum(), (A,)),
    (lambda a: ad.relu(a).sum(0)[1] + a[0, 1] * a[0, 1] + a[np.array([0, 0, 2])].sum(), (A,)),
    (lambda a, b: (ad.concatenate([a, b.swapaxes(0, 1)[:1, :]]) ** 3).sum() + ad.stack([a, 2 * a]).mean(0).reshape(12)[5], (A, B)),
    (lambda a: 1 / (3 - a.mean()) + (5 - a)[2, 2], (A,)),
    (lambda c: (c @ c.conj().swapaxes(0, 1)).abs2().sum(), (C,)),
    (lambda c, a: (ad.exp(1j * c[0]) * (a @ a.swapaxes(0, 1))[0]).real.sum() + ad.log(c).abs2().sum(), (C, A)),
    (lambda c: ((c ** 3 - c) / (c + 4)).real.sum(), (C,)),
])
def test_every_operation_against_differences(f, inputs):
    assert check_gradient(f, *inputs) < 1e-6


def test_complex_convention_goes_downhill():
    target = 0.3 - 0.8j
    loss = lambda z: (z - target).abs2().sum()
    z = np.array([1 + 1j])
    _, [g] = gradient(loss, z)
    assert g == pytest.approx(2 * (z - target))
    [found], losses = minimise(loss, [z], steps=400, rate=0.03)
    assert abs(found[0] - target) < 1e-3 and losses[-1] < 1e-5
    # a real input keeps a real derivative even if the calculation is complex
    _, [g] = gradient(lambda a: (ad.exp(1j * a) * (1 + 2j)).abs2().sum() + (1j * a * 1j).real.sum(), np.ones(3))
    assert g.dtype == float and g == pytest.approx(-np.ones(3))


def test_graphs_are_used_again_and_can_be_deep():
    x = Var(2.0)
    y = x * x + x
    y.backward(); y.backward()
    assert x.grad == 5
    v = Var(1.0)
    y = v
    for _ in range(5000):
        y = y * 1.0001
    y.backward()
    assert v.grad == pytest.approx(1.0001 ** 5000)
    for bad in (Var(np.ones(2)), Var(1j)):
        with pytest.raises(ValidationError):
            bad.backward()
    with pytest.raises(ValidationError):
        minimise(lambda a: ad.log(a).sum(), [np.array([-1.0])], steps=3)
    with pytest.raises(ValidationError):
        Var(A) @ V


def dense(model, row, w):
    """The state from full matrices; no code of the models is used."""
    p = {"X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1]), "P": np.diag([0, 1]), "I": np.eye(2)}
    n, s = model.n_qubits, None
    s = np.eye(1 << n)[0].astype(complex)

    def on(names):
        m = np.eye(1)
        for q in reversed(range(n)):
            m = np.kron(m, p[names.get(q, "I")])
        return m
    axes = {"Rx": "X", "Ry": "Y", "Rz": "Z", "RXX": "XX", "RYY": "YY", "RZZ": "ZZ", "CRx": "PX", "CRy": "PY", "CRz": "PZ"}
    from scipy.linalg import expm
    for t in model.turns:
        if t.gate == "CZ":
            s = s - 2 * on({q: "P" for q in t.qubits}) @ s
        elif t.gate == "CNOT":
            c, q = t.qubits
            s = s - on({c: "P"}) @ s + on({c: "P", q: "X"}) @ s
        else:
            a = t.offset + (0 if t.bias is None else w[t.bias]) + (0 if t.feature is None else row[t.feature] * (1 if t.scale is None else w[t.scale]))
            s = expm(-0.5j * a * on(dict(zip(t.qubits, axes[t.gate])))) @ s
    return s


MODELS = [reuploading(2, qubits=2, layers=2), convolutional(4), recurrent(3), Model("all gates", 3, 5, 2, (Turn("Rx", (0,), 0), Turn("Ry", (1,), None, None, 0), Turn("CNOT", (0, 2)), Turn("CRx", (1, 2), 1, 2, 1), Turn("RYY", (0, 2), 3), Turn("CZ", (1, 2)), Turn("CRz", (2, 0), 4), Turn("CRy", (0, 1), 0), Turn("Rx", (0,), 3, offset=0.4)), (0, 2))]


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.name)
def test_quantum_node_against_differences_shifts_and_dense_matrices(model):
    r = np.random.default_rng(3)
    x, w = r.normal(size=(3, model.n_features)), r.normal(size=model.n_weights)
    out = quantum(model, x, w).value
    for k in range(3):
        p = np.abs(dense(model, x[k], w)) ** 2
        assert out[k] == pytest.approx([sum(v * (1 - 2 * (i >> q & 1)) for i, v in enumerate(p)) for q in range(model.n_qubits)], abs=1e-12)
    pick = r.normal(size=out.shape)
    assert check_gradient(lambda a, b: (quantum(model, a, b) * pick).sum() + (quantum(model, a, b) ** 2).mean(), x, w) < 1e-7
    assert check_gradient(lambda a, b: (probabilities(model, a, b) ** 2).sum(), x, w) < 1e-7
    slopes, circuits = shift_rule(model, x, w)
    want = [gradient(lambda b, k=k: quantum(model, x[k:k + 1], b, qubits=model.readout).mean(), w)[1][0] for k in range(3)]
    assert slopes == pytest.approx(np.array(want), abs=1e-10)
    assert circuits == 3 * sum(4 if t.gate.startswith("CR") else 2 for t in model.turns if t.bias is not None or t.scale is not None)
    assert model.gradient(x, w, np.tile(model._z, (3, 1))) == pytest.approx(slopes.sum(0), abs=1e-10)


def test_kernel_node():
    m = reuploading(2, qubits=2, layers=1)
    r = np.random.default_rng(1)
    x, w, g = r.normal(size=(4, 2)), r.normal(size=m.n_weights), r.normal(size=(4, 4))  # g is not symmetric
    k = overlaps(m, x, w).value
    s = [dense(m, row, w) for row in x]
    assert k == pytest.approx(np.array([[abs(np.vdot(a, b)) ** 2 for b in s] for a in s]), abs=1e-12)
    assert check_gradient(lambda a, b: (overlaps(m, a, b) * g).sum(), x, w) < 1e-7


def test_hybrid_network_learns_its_input_layer():
    """Classical layer, circuit, classical layer: all three get derivatives and the loss falls."""
    m = Model("two", 2, 2, 2, (Turn("Ry", (0,), feature=0), Turn("Ry", (1,), feature=1), Turn("CNOT", (0, 1)), Turn("Ry", (1,), 0), Turn("Rx", (0,), 1)), (0,))
    r = np.random.default_rng(2)
    x = r.normal(size=(30, 5))
    y = np.sin(x @ np.arange(5) / 3)[:, None]
    f = lambda a, w, b: ((quantum(m, ad.tanh(Var(x) @ a), w) @ b - y) ** 2).mean()
    start = [0.3 * r.normal(size=(5, 2)), r.normal(size=2), r.normal(size=(2, 1))]
    assert check_gradient(f, *start) < 1e-7
    p, losses = minimise(f, start, steps=150, rate=0.05)
    assert losses[-1] < 0.3 * losses[0] and all(not np.allclose(a, b) for a, b in zip(p, start))


def test_shift_rule_with_shots_is_unbiased():
    m = reuploading(1, qubits=1, layers=1)
    x, w = [[0.4]], np.array([0.3, 0.7, -0.2, 0.5, 0.9])
    exact, circuits = shift_rule(m, x, w)
    runs = np.array([shift_rule(m, x, w, shots=200, seed=s)[0][0] for s in range(300)])
    assert np.abs(runs.mean(0) - exact[0]).max() < 5 * runs.std(0).max() / math.sqrt(300) and circuits == 6


def test_wrong_shapes_are_refused():
    m = reuploading(2)
    with pytest.raises(ValidationError):
        quantum(m, np.ones((2, 3)), np.ones(m.n_weights))
    with pytest.raises(ValidationError):
        pullback(m, np.ones((2, 2)), np.ones(m.n_weights), np.ones((2, 3)))
