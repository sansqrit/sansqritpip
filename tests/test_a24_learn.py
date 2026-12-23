"""Learning models: states, gradients, symmetries and the comparison with classical methods."""
import itertools

import numpy as np
import pytest

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.learn_a24 import BASELINES, Model, Turn, convolutional, experiment, fit, graph_network, recurrent, reuploading, search_architecture
from sansqrit.quantum.simulator import StatevectorSimulator

MODELS = [reuploading(2), reuploading(3, qubits=3, layers=2), convolutional(4), recurrent(3), graph_network(3)]


def circles(n=80, seed=0):
    x = np.random.default_rng(seed).uniform(-1, 1, (n, 2))
    return x, np.where((x ** 2).sum(1) < 0.6, 1.0, -1.0)


@pytest.mark.parametrize("m", MODELS, ids=lambda m: m.name + str(m.n_qubits))
def test_states_match_the_circuit_simulator(m):
    rng = np.random.default_rng(1)
    x, w = rng.normal(size=(2, m.n_features)), rng.normal(size=m.n_weights)
    for row, state in zip(x, m.states(x, w)):
        assert np.allclose(StatevectorSimulator().statevector(m.circuit(row, w)), state, atol=1e-10)


@pytest.mark.parametrize("m", MODELS, ids=lambda m: m.name + str(m.n_qubits))
def test_gradients_match_finite_differences(m):
    rng = np.random.default_rng(2)
    x, w = rng.normal(size=(3, m.n_features)), rng.normal(size=m.n_weights)
    d = rng.normal(size=(3, 1 << m.n_qubits))
    f = lambda v: float((np.abs(m.states(x, v)) ** 2 * d).sum())
    g = m.gradient(x, w, d)
    for k in range(m.n_weights):
        e = np.eye(m.n_weights)[k] * 1e-5
        assert g[k] == pytest.approx((f(w + e) - f(w - e)) / 2e-5, abs=1e-7)


def test_gradient_matches_the_parameter_shift_rule():
    m = reuploading(1, qubits=1, layers=1)
    w = np.array([0.3, 0.8, -0.4, 0.2, 0.5])
    shift = lambda k: (m.predict([[0.6]], w + np.pi / 2 * np.eye(5)[k])[0] - m.predict([[0.6]], w - np.pi / 2 * np.eye(5)[k])[0]) / 2
    g = m.gradient([[0.6]], w, m._z)
    assert g[[0, 2, 4]] == pytest.approx([shift(0), shift(2), shift(4)], abs=1e-12)


def test_graph_network_ignores_the_order_of_nodes():
    n, m = 4, graph_network(4)
    rng = np.random.default_rng(3)
    node, a, w = rng.normal(size=n), np.triu(rng.normal(size=(n, n)), 1), rng.normal(size=m.n_weights)
    a += a.T
    row = lambda p: np.concatenate([node[p], [a[p[i], p[j]] for i, j in itertools.combinations(range(n), 2)]])
    values = [m.predict([row(np.array(p))], w)[0] for p in itertools.permutations(range(n))]
    assert np.ptp(values) < 1e-12 and np.ptp(m.predict(rng.normal(size=(5, m.n_features)), w)) > 1e-3


def test_weights_are_shared():
    assert convolutional(8).n_weights == 3 * 7 + 1 and recurrent(3).n_weights == recurrent(9).n_weights
    assert graph_network(3).n_weights == graph_network(6).n_weights


def test_a_learnable_problem_is_learned_and_compared():
    x, y = circles()
    r = experiment(reuploading(2), x, y, steps=80, seeds=(0, 1), shots=500)
    assert r["accuracy"] >= 0.8 and set(r["classical"]) == set(BASELINES) and r["verdict"] in {"no clear difference", "classical method better", "model better on this data"}
    assert all(run["loss"][1] < run["loss"][0] and run["hardware_circuits"] > 0 and run["training_seconds"] > 0 and run["train_rows"] + run["test_rows"] == 80 for run in r["runs"])
    assert r["shots"] == 500 and r["seeds"] == [0, 1] and "not evidence" in r["scope"]


def test_random_labels_are_not_learned():
    """Held-out accuracy stays near one half if there is nothing to learn, for every method."""
    x, _ = circles(120)
    y = np.random.default_rng(5).choice([-1.0, 1.0], 120)
    r = experiment(reuploading(2), x, y, steps=30, seeds=(0, 1, 2))
    assert all(0.3 < v < 0.7 for v in (r["accuracy"], *r["classical"].values()))


@pytest.mark.parametrize("name", ["convolutional", "recurrent", "graph"])
def test_the_other_models_learn_their_kind_of_data(name):
    rng = np.random.default_rng(6)
    if name == "convolutional":  # where a row is bright: left or right half
        y = rng.choice([-1.0, 1.0], 60)
        x = 0.3 * rng.normal(size=(60, 4)) + np.where(y[:, None] > 0, [1.5, 1.5, 0, 0], [0, 0, 1.5, 1.5])
        m = convolutional(4)
    elif name == "recurrent":  # rising or falling
        y = rng.choice([-1.0, 1.0], 60)
        x = y[:, None] * np.linspace(-1, 1, 4) + 0.2 * rng.normal(size=(60, 4))
        m = recurrent(4)
    else:  # dense or sparse graphs with equal node values
        y = rng.choice([-1.0, 1.0], 60)
        x = np.column_stack([np.ones((60, 4)), rng.random((60, 6)) < np.where(y > 0, 0.85, 0.15)[:, None]]).astype(float)
        m = graph_network(4)
    r = experiment(m, x, y, steps=60, seeds=(0, 1))
    assert r["accuracy"] >= 0.8, r["accuracy"]


def test_shots_converge_and_are_repeatable():
    m, w = reuploading(2), np.random.default_rng(0).normal(size=reuploading(2).n_weights)
    x = circles(20)[0]
    exact = m.predict(x, w)
    assert np.abs(m.predict(x, w, shots=200_000, seed=1) - exact).max() < 0.015
    assert np.array_equal(m.predict(x, w, shots=50, seed=1), m.predict(x, w, shots=50, seed=1)) and not np.array_equal(m.predict(x, w, shots=50, seed=1), m.predict(x, w, shots=50, seed=2))


def test_architecture_search_keeps_test_rows_apart():
    x, y = circles(100)
    models = [reuploading(2, qubits=1, layers=1), reuploading(2, layers=3), reuploading(2, layers=2, entangle=False)]
    r = search_architecture(models, x, y, steps=60)
    best = max(c["validation_accuracy"] for c in r["candidates"])
    assert r["candidates"][r["chosen"]]["validation_accuracy"] == best and r["rows"] == {"train": 50, "validation": 25, "test": 25} and r["chosen"] != 0
    order = np.random.default_rng(0).permutation(100)
    changed = y.copy()
    changed[order[75:]] *= -1  # other test labels change the test result only
    again = search_architecture(models, x, changed, steps=60)
    assert again["chosen"] == r["chosen"] and np.array_equal(again["weights"], r["weights"]) and again["test_accuracy"] == pytest.approx(1 - r["test_accuracy"])


def test_bad_models_and_data():
    with pytest.raises(ResourceLimitExceeded):
        Model("big", 11, 0, 0, (), (0,))
    for turn in (Turn("H", (0,)), Turn("Rx", (3,)), Turn("Rx", (0,), 5), Turn("CZ", (0, 0)), Turn("Rx", (0,), scale=0)):
        with pytest.raises(ValidationError):
            Model("bad", 2, 1, 1, (turn,), (0,))
    x, y = circles(20)
    for call in (lambda: fit(reuploading(2), x, y * 2), lambda: fit(reuploading(3), x, y), lambda: experiment(reuploading(2), x, np.ones(20)), lambda: convolutional(6)):
        with pytest.raises(ValidationError):
            call()
