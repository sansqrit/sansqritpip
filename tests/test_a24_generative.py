"""Autoencoder, Boltzmann machine, reservoir, generator, policies and metrics, each against an independent reference."""
import numpy as np
import pytest
import scipy.linalg

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.generative_a24 import (BoltzmannMachine, Task, adversarial_generator, autoencoder, boltzmann, brick, descend, exact_metric, jacobian, learn_policy, metric_from_shots, reservoir_benchmark, reservoir_features,
                                     tangent_kernel_prediction, w_probability)
from sansqrit.learn_a24 import Model, Turn, reuploading


def low_rank_states(n=3, rank=2, count=40, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.normal(size=(1 << n, 1 << n)) + 1j * rng.normal(size=(1 << n, 1 << n)))[0][:, :rank]
    s = (rng.normal(size=(count, rank)) + 1j * rng.normal(size=(count, rank))) @ basis.T + noise * rng.normal(size=(count, 1 << n))
    return s / np.linalg.norm(s, axis=1, keepdims=True)


def test_autoencoder_approaches_the_bound_and_never_beats_it():
    r = autoencoder(low_rank_states(noise=0.1), 1, layers=5, steps=250)
    assert r["kept"]["train"] <= r["best_possible_train"] + 1e-9 and r["kept"]["train"] > r["best_possible_train"] - 0.06
    assert abs(r["kept"]["test"] - r["classical_projection_test"]) < 0.1 and abs(r["kept"]["test_from_shots"] - r["kept"]["test"]) < 0.02
    assert r["fidelity"]["test"] >= r["kept"]["test"] ** 2 - 1e-9 and r["losses"][-1] < r["losses"][0]
    for bad in (lambda: autoencoder(low_rank_states() * 2, 1), lambda: autoencoder(low_rank_states(), 3)):
        with pytest.raises(ValidationError):
            bad()


def test_boltzmann_probabilities_and_gradient():
    m, w = BoltzmannMachine(3), np.random.default_rng(1).normal(size=9)
    e = scipy.linalg.expm(np.tensordot(w, m.terms, 1))
    assert np.allclose(m.probabilities(w), np.diag(e) / np.trace(e))
    target = np.random.default_rng(2).dirichlet(np.ones(8))
    loss, g = m.loss_and_gradient(w, target)
    assert loss == pytest.approx(-(target * np.log(np.diag(e) / np.trace(e))).sum())
    for k in range(9):
        d = np.eye(9)[k] * 1e-5
        assert g[k] == pytest.approx((m.loss_and_gradient(w + d, target)[0] - m.loss_and_gradient(w - d, target)[0]) / 2e-5, abs=1e-7)


def test_boltzmann_machines_on_the_same_data():
    rng = np.random.default_rng(3)
    p = np.exp(np.array([2.0 * (k.bit_count() % 2 == 0) for k in range(8)]))  # parity: beyond pair couplings
    draw = lambda n: rng.choice(8, n, p=p / p.sum())
    held = draw(2000)
    r = boltzmann(draw(2000), held, 3)
    for name in ("quantum", "classical"):
        assert r[name]["train"] >= r["lowest_possible"]["train"] - 1e-9 and r[name]["probabilities"].sum() == pytest.approx(1)
    assert r["quantum"]["train"] <= r["classical"]["train"] + 1e-3
    for name in ("quantum", "classical"):
        exact = np.abs(r[name]["probabilities"] - np.bincount(held, minlength=8) / 2000).sum() / 2
        assert r[name]["distance_from_shots"] == pytest.approx(exact, abs=0.05) and r["shots"] == 2000
    assert (r["quantum"]["parameters"], r["classical"]["parameters"]) == (9, 6)
    with pytest.raises(ResourceLimitExceeded):
        BoltzmannMachine(8)
    with pytest.raises(ValidationError):
        boltzmann(np.array([9]), np.array([0]), 3)


def test_reservoir_forgets_its_start_and_depends_on_the_past():
    u = np.random.default_rng(0).random(60)
    a, b = reservoir_features(u), reservoir_features(np.concatenate([1 - u[:10], u[10:]]))
    gap = np.abs(a - b).max(1)
    assert gap[10] > 1e-2 and gap[-1] < 1e-2 * gap[10] and np.abs(a).max() <= 1 + 1e-9
    assert np.array_equal(reservoir_features(u, shots=100), reservoir_features(u, shots=100))


def test_reservoir_memory_against_classical_methods():
    u = np.random.default_rng(1).random(400)
    past = np.concatenate([[0, 0], u[:-2]])
    r = reservoir_benchmark(u, past, seeds=(0, 1))
    assert r["linear_on_past_inputs"] > 0.999 and r["exact"] > 0.5 and r["with_shots"] <= r["exact"] + 0.05 and 0 <= r["echo_state_network"] <= 1
    noise = np.random.default_rng(2).random(400)
    assert reservoir_benchmark(u, noise, seeds=(0,))["exact"] < 0.1  # nothing to learn
    with pytest.raises(ValidationError):
        reservoir_benchmark(u, np.ones(400))


def test_generator_learns_correlated_bits():
    samples = np.random.default_rng(4).choice([0, 3, 4, 7], 4000, p=[0.4, 0.4, 0.1, 0.1])
    r = adversarial_generator(samples, 3)
    assert r["distance"]["average_of_second_half"] < 0.6 * r["independent_bits"] and r["distance"]["average_of_second_half"] < r["distance"]["start"], r["distance"]
    assert r["data_noise"] < 0.1 and r["shots"] == 300 * 500 and w_probability(r["model"], r["weights"]).sum() == pytest.approx(1)


def corridor(n=4):
    """Action 0 walks right to the goal, action 1 walks back; a step costs a little."""
    move, reward = np.zeros((n + 1, 2, n + 1)), np.full((n + 1, 2), -0.05)
    for s in range(n):
        move[s, 0, s + 1] = 0.9; move[s, 0, s] = 0.1
        move[s, 1, max(s - 1, 0)] = 1
    reward[n - 1, 0] = 0.9
    move[n, :, n], reward[n] = 1, 0
    return Task(move, reward)


def test_policy_learning_between_random_and_optimal():
    t = corridor()
    r = learn_policy(t, seeds=(0, 1))
    assert r["random"] < r["quantum"] <= r["optimal"] + 1e-9 and r["table"] <= r["optimal"] + 1e-9
    assert r["quantum"] > r["random"] + 0.7 * (r["optimal"] - r["random"]) and r["shots"] == 80 * 20 * 20
    best = max(t.value(np.array([[1 - (k >> s & 1), k >> s & 1] for s in range(5)], dtype=float)) for k in range(32))
    assert t.best() == pytest.approx(best, abs=1e-9)  # every fixed policy tried
    with pytest.raises(ValidationError):
        Task(np.ones((2, 2, 2)), np.zeros((2, 2)))


def plain(layers=1):
    return brick(2, layers)


def test_metric_from_shots_matches_the_exact_one():
    m, w = plain(), np.random.default_rng(5).normal(size=plain().n_weights)
    exact = exact_metric(m, [], w)
    states = lambda v: m.states(np.zeros((1, 0)), v)[0]
    d = np.array([(states(w + e) - states(w - e)) / 2e-5 for e in np.eye(len(w)) * 1e-5])
    s = states(w)
    assert np.allclose(exact, (d.conj() @ d.T - np.outer((d @ s.conj()).conj(), d @ s.conj())).real, atol=1e-8)
    r = metric_from_shots(m, [], w, shots=20_000, seed=1)
    assert np.all(np.abs(r["metric"] - exact) < 5 * r["standard_error"] + 1e-12) and np.abs(r["metric"] - exact).max() < 0.02
    assert np.allclose(r["fisher"], 4 * r["metric"]) and r["shots"] == r["circuits"] * 20_000
    one = Model("one", 1, 1, 0, (Turn("Ry", (0,), 0),), (0,))
    assert exact_metric(one, [], [0.3]) == pytest.approx(0.25) and metric_from_shots(one, [], [0.3], shots=10 ** 6)["fisher"][0, 0] == pytest.approx(1, abs=0.01)
    with pytest.raises(ValidationError):
        metric_from_shots(reuploading(2), [0, 0], np.zeros(reuploading(2).n_weights))


def test_metric_agrees_with_the_earlier_implementation():
    from sansqrit.quantum.circuit_ir import CircuitIR, Parameter
    from sansqrit.qml_a14 import geometry
    m, w = plain(), np.random.default_rng(6).normal(size=plain().n_weights)
    names, c = [Parameter(f"p{k:02d}") for k in range(len(w))], CircuitIR(2)
    for t in m.turns:
        c.append(t.gate, t.qubits, [names[t.bias]] if t.bias is not None else [])
    g = geometry(c, dict(zip(names, w)))
    metric = next(np.asarray(v) for k, v in (g.items() if isinstance(g, dict) else vars(g).items()) if "metric" in k)
    assert np.allclose(metric, exact_metric(m, [], w), atol=1e-8)


def test_natural_gradient_uses_shots_and_reports_them():
    m, d = plain(2), np.array([0.0, 1, 1, 2])
    w = np.random.default_rng(7).normal(size=m.n_weights)
    runs = {k: descend(m, [], w, d, **o) for k, o in {"plain": {"natural": False}, "natural": {"natural": True}, "sampled": {"natural": True, "shots": 500, "steps": 15}}.items()}
    assert all(r["losses"][-1] < r["losses"][0] for r in runs.values()) and runs["natural"]["losses"][15] < runs["plain"]["losses"][15]
    assert all(r["classical_optimum"] == 0 <= min(r["losses"]) for r in runs.values())
    assert runs["sampled"]["metric_shots"] > 0 == runs["natural"]["metric_shots"]


def test_tangent_kernel_on_held_out_data():
    rng = np.random.default_rng(8)
    x, z = rng.uniform(-1, 1, (60, 1)), rng.uniform(-1, 1, (40, 1))
    f = lambda v: 0.8 * np.sin(3 * v[:, 0])
    m = reuploading(1, qubits=2, layers=3)
    r = tangent_kernel_prediction(m, x, f(x), z, f(z))
    assert r["error"] < 0.2 * r["mean_only"] and len(r["classical"]) == 2 and np.linalg.eigvalsh(r["kernel"]).min() > -1e-9
    w = np.random.default_rng(0).normal(0, 0.5, m.n_weights)
    j, e = jacobian(m, x[:2], w), np.eye(m.n_weights) * 1e-5
    assert np.allclose(j, np.array([(m.predict(x[:2], w + d) - m.predict(x[:2], w - d)) / 2e-5 for d in e]).T, atol=1e-7)
