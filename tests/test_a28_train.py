"""Training methods against dense matrices, known answers and classical methods; no test asks for a quantum advantage."""
import math

import numpy as np
import pytest

from sansqrit import autodiff_a28 as ad
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.generative_a24 import BoltzmannMachine, Task
from sansqrit.kernels_a28 import FidelityKernel, feature_map
from sansqrit.learn_a24 import Model, Turn, reuploading
from sansqrit.study_a28 import circuit_net, compare, dataset, kernel_ridge, linear, rbf, recurrent_net
from sansqrit.train_a28 import (AmplitudeKernel, Noise, NoisyModel, adjusted_rand, autoregressive, cluster_study, compression_study, embedding_study, embeddings, ensemble_study, generator_study, gradient_spread, isolation_forest, kernel_clusters, kernel_novelty,
                                layerwise_study, natural_study, neural_energy, noise_aware_study, novelty_study, policy_study, shot_training, silhouette, stack, state_metric, tempered_samples, transfer_study)


# ------------------------------------------------------------------ noise
def reference(model, row, w, noise):
    """Kraus operators as full matrices."""
    n = model.n_qubits
    paulis = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]

    def on(ops):
        m = np.eye(1)
        for q in reversed(range(n)):
            m = np.kron(m, ops.get(q, np.eye(2)))
        return m
    r = np.zeros((1 << n, 1 << n), complex)
    r[0, 0] = 1
    from dataclasses import replace
    for t in model.turns:
        one = replace(model, turns=(t,))
        u = np.array([_act(one, row, w, k) for k in range(1 << n)]).T
        r = u @ r @ u.conj().T
        p = noise.one if len(t.qubits) == 1 else noise.two
        k = 4 ** len(t.qubits)
        r = (1 - p) * r + p / k * sum((m := on(dict(zip(t.qubits, [paulis[(i >> 2 * j) % 4] for j in range(len(t.qubits))])))) @ r @ m.conj().T for i in range(k))
    z = sum(on({q: paulis[3]}) for q in model.readout) / len(model.readout)
    return (1 - 2 * noise.readout) * np.trace(r @ z).real


def _act(one, row, w, k):
    from sansqrit.learn_a24 import _GATES, _turn
    s = np.zeros((1, 1 << one.n_qubits), complex)
    s[0, k] = 1
    t = one.turns[0]
    return _turn(s, one._acts[0], one._angle(t, np.atleast_2d(row), w) if t.gate in _GATES else None)[0]


def test_noisy_model_against_kraus_operators_and_differences():
    m = Model("mix", 3, 5, 2, (Turn("Ry", (0,), 0, None, 0), Turn("CNOT", (0, 2)), Turn("RXX", (1, 2), 1), Turn("CRy", (2, 1), 2, 3, 1), Turn("CZ", (0, 1)), Turn("Rx", (2,), 4), Turn("Rz", (1,), 0)), (0, 2))
    r = np.random.default_rng(0)
    x, w, noise = r.normal(size=(3, 2)), r.normal(size=5), Noise("cal 7", 0.03, 0.11, 0.04)
    f = NoisyModel(m, noise)
    assert f.predict(x, w) == pytest.approx([reference(m, row, w, noise) for row in x], abs=1e-12)
    c, g = r.normal(size=3), []
    for e in np.eye(5) * 1e-6:
        g.append(c @ (f.predict(x, w + e) - f.predict(x, w - e)) / 2e-6)
    assert f.gradient(x, w, c) == pytest.approx(np.array(g), abs=1e-8)
    assert NoisyModel(m, Noise("none", 0, 0)).predict(x, w) == pytest.approx(m.predict(x, w), abs=1e-12)
    many = f.predict(x[:1], w, shots=200_000, seed=1)[0]
    assert abs(many - f.predict(x[:1], w)[0]) < 5 / math.sqrt(200_000)
    assert abs(NoisyModel(m, Noise("full", 1, 1)).predict(x, w)).max() < 1e-12  # nothing is left
    with pytest.raises(ResourceLimitExceeded):
        NoisyModel(stack(6, 1), noise)
    for bad in ({"one": -1}, {"two": 2}, {"readout": 0.6}, {"calibration": ""}):
        with pytest.raises(ValidationError):
            Noise(**{"calibration": "a", "one": 0, "two": 0, **bad})


def test_noise_aware_training_report():
    x, y = dataset("moons", 40)
    r = noise_aware_study(reuploading(2, layers=1), x, 2 * y - 1, Noise("cal 2026-12-01", 0.02, 0.08, 0.05), steps=40, seeds=(0, 1, 2))
    t = r["table"]
    assert r["calibration"] == "cal 2026-12-01" and set(t) == {"ideal", "noisy"} and all(math.isfinite(v["standard_error"]) for k in t.values() for v in k.values())
    train_goal = t["noisy"]["noisy_loss"]["mean"] <= t["ideal"]["noisy_loss"]["mean"] + 2 * t["ideal"]["noisy_loss"]["standard_error"]
    assert train_goal and len(r["runs"]) == 6


# ------------------------------------------------------------------ training
def test_shots_grow_only_when_noise_covers_the_slope():
    x = np.linspace(-1, 1, 6)[:, None]
    m = reuploading(1, qubits=1, layers=1)
    y = m.predict(x, np.array([0.9, 0.4, -0.3, 0.8, 0.2]))
    a, b = (shot_training(m, x, y, budget=400_000, adaptive=k, seed=1) for k in (True, False))
    assert all(r["shots_used"] <= 400_000 for r in (a, b)) and a["steps"] < b["steps"] and {h["shots"] for h in b["history"]} == {20}
    shots = [h["shots"] for h in a["history"]]
    assert shots == sorted(shots) and shots[-1] > shots[0]
    for h, after in zip(a["history"], shots[1:]):
        assert (after > h["shots"]) == (h["noise"] > h["length"])
    start = np.mean((m.predict(x, np.random.default_rng(1).normal(0, 0.5, m.n_weights)) - y) ** 2)
    assert a["loss"] < start / 5
    # the predicted noise is the real spread of the derivative
    from sansqrit.autodiff_a28 import shift_rule
    w = np.random.default_rng(1).normal(0, 0.5, m.n_weights)
    g = []
    for s in range(300):
        out = m.predict(x, w, shots=20, seed=2 * s)
        g.append((2 * (out - y)[:, None] * shift_rule(m, x, w, shots=20, seed=2 * s + 1)[0]).mean(0))
    real = math.sqrt(np.var(g, axis=0).sum())
    assert 0.6 < a["history"][0]["noise"] / real < 1.7
    with pytest.raises(ValidationError):
        shot_training(m, x, y, budget=0)


def test_gradient_spread_finds_a_plateau_and_a_way_out():
    deep = lambda n: Model("deep", n, stack(n, 2 * n).n_weights, 0, stack(n, 2 * n).turns, tuple(range(n)))
    everywhere = gradient_spread(deep, (2, 4, 6), draws=60)
    shallow = gradient_spread(lambda n: stack(n, 1), (2, 4, 6), draws=60)
    assert everywhere["halving"] < -0.8 and abs(shallow["halving"]) < 0.4 and everywhere["classical_halving"] > everywhere["halving"]
    assert all(r["interval"][0] <= r["variance"] <= r["interval"][1] for r in everywhere["rows"])
    # exact check: one Ry on |0>, <Z> = cos w, so the variance of -sin w is 1/2
    r = gradient_spread(lambda n: Model("one", n, 1, 0, (Turn("Ry", (0,), 0),), (0,)), (1, 2), draws=3000)
    assert r["rows"][0]["variance"] == pytest.approx(0.5, abs=0.03)


def test_layerwise_uses_the_same_budget():
    x, y = dataset("curve", 24)
    r = layerwise_study(x, np.clip(y, -1, 1), qubits=3, layers=2, steps=40, seeds=(0, 1))
    used = {k: {q["circuits_per_row"] for q in r["runs"] if q["start"] == k} for k in r["mean_loss"]}
    assert used["random start"] == {r["budget_circuits_per_row"]} and max(used["layer by layer"]) <= r["budget_circuits_per_row"] and min(used["layer by layer"]) > 0.9 * r["budget_circuits_per_row"]
    assert all(q["loss"] < q["first_loss"] and q["gradient_variance_at_start"] > 0 for q in r["runs"]) and set(r["classical"]) == {"linear", "network of equal size"}


def test_metric_and_natural_gradient():
    m = Model("shared", 3, 4, 2, (Turn("Ry", (0,), 0, 1, 0), Turn("CNOT", (0, 1)), Turn("CRy", (1, 2), 2), Turn("RXX", (0, 2), 0), Turn("Rz", (1,), None, 3, 1), Turn("CRx", (0, 1), 3), Turn("Rx", (1,), 2)), (0,))
    r = np.random.default_rng(0)
    x, w, h = r.normal(size=(3, 2)), r.normal(size=4), 1e-5
    want = np.zeros((4, 4))
    for row in x:
        s = m.states(row, w)[0]
        d = np.array([(m.states(row, w + h * e)[0] - m.states(row, w - h * e)[0]) / (2 * h) for e in np.eye(4)])
        a = d @ s.conj()
        want += (d.conj() @ d.T - np.outer(a.conj(), a)).real / 3
    assert state_metric(m, x, w) == pytest.approx(want, abs=1e-8)
    from sansqrit.generative_a24 import exact_metric
    one = stack(2, 2)
    v = r.normal(size=one.n_weights)
    assert state_metric(one, np.zeros((1, 0)), v) == pytest.approx(exact_metric(one, [], v), abs=1e-12)
    x, y = dataset("curve", 30)
    q = natural_study(reuploading(2, layers=1), x, np.clip(y, -1, 1), steps=25, seeds=(0, 1))
    assert set(q["table"]) == {"plain", "natural", "adam", "linear regression", "RBF kernel"} and len(q["runs"]) == 10 and q["circuits_per_step"]["natural"] > 3 * q["circuits_per_step"]["plain"]
    assert q["table"]["natural"]["training"] < q["table"]["plain"]["training"]


def test_ensembles():
    x, y = dataset("moons", 48, noise=0.2)
    r = ensemble_study(lambda k: circuit_net(reuploading(2, layers=1)), x, y, members=3, steps=30, seeds=(0, 1))
    assert r["steps_in_total"] == {"ensemble": 30, "one long training": 30, "one member": 10, "classical ensemble": 30} and set(r["table"]) == set(r["steps_in_total"])
    from sansqrit.train_a28 import ensemble
    f = ensemble(lambda k: circuit_net(reuploading(2, layers=1)), 3, steps=6)(x, y, 0)
    assert f(x) == pytest.approx(np.mean([g(x) for g in f.members], axis=0)) and np.ptp([g(x)[0] for g in f.members]) > 1e-3


# ------------------------------------------------------------------ embeddings and transfer
def test_embeddings_against_circuits():
    from sansqrit.synthesis_a22 import prepare_state
    e = embeddings(3)
    a, b = np.random.default_rng(0).normal(size=(2, 4, 3))
    pad = lambda v: np.append(v, 0) / np.linalg.norm(v)
    s, t = (np.array([prepare_state(pad(r))[0].statevector() for r in v]) for v in (a, b))
    assert AmplitudeKernel()(a, b) == pytest.approx(np.abs(s.conj() @ t.T) ** 2, abs=1e-9)
    assert e["angle"]["kernel"](a, b) == pytest.approx(np.prod(np.cos((a[:, None] - b[None]) / 2) ** 2, axis=2)) and e["angle"]["two_qubit_gates"] == 0
    assert e["amplitude"]["qubits"] == 2 and e["amplitude"]["two_qubit_gates"] > 0 and e["two layers on half the qubits"]["qubits"] == 2


def test_embedding_search():
    x, y = dataset("rings", 60)
    r = embedding_study(x, y, seeds=(0, 1))
    assert len(set(r["trials_per_family"].values())) == 1 and len(r["chosen"]) == 2
    for q in r["runs"]:  # the choice follows from the validation numbers alone
        assert q["chosen"] == max(q["trials"], key=lambda t: t["validation"])["candidate"]
    tight = embedding_study(x, y, seeds=(0,), max_two_qubit_gates=0)
    assert "two layers" in tight["too_large"] and all("two layers," not in t["candidate"] for q in tight["runs"] for t in q["trials"])


def test_transfer():
    # source: which of two directions; target: the same question with few rows
    r = np.random.default_rng(0)
    x = r.normal(size=(400, 6))
    y = (x[:, 0] * 2 + x[:, 1] - x[:, 2] > 0).astype(float)  # the source teaches which direction matters
    t = transfer_study((x[:360], y[:360]), (x[360:], y[360:]), steps=40, seeds=(0, 1, 2))
    n = t["trained_numbers"]
    assert abs(n["circuit head"] - n["classical head"]) <= 0.35 * n["circuit head"] and set(t["table"]) == {"circuit head", "classical head", "circuit head, untrained body", "classical head, untrained body", "network from scratch"}
    assert t["table"]["circuit head"]["auc"] > t["table"]["circuit head, untrained body"]["auc"] and t["source_rows"] == 360
    with pytest.raises(ValidationError):
        transfer_study((x, y), (x[:, :2], y))


# ------------------------------------------------------------------ unlabelled rows
def test_novelty_methods():
    r = np.random.default_rng(0)
    a = r.uniform(0, 2 * math.pi, 120)
    normal = np.column_stack([np.cos(a), np.sin(a)]) + 0.05 * r.normal(size=(120, 2))
    strange = 0.25 * r.normal(size=(15, 2))  # inside the ring
    out = novelty_study(normal, strange, seeds=(0, 1))
    t = out["table"]
    assert set(t) == {"quantum kernel", "RBF kernel", "isolation forest", "autoencoder"} and out["chance_level"] == pytest.approx(15 / 75)
    assert t["quantum kernel"]["average_precision"] > 0.6 and t["RBF kernel"]["average_precision"] > 0.9 and all(0 <= v["false_reports"] <= 1 for v in t.values())
    # a linear kernel gives the squared error of ordinary principal components
    x = r.normal(size=(50, 4)) @ np.diag([5, 3, 0.2, 0.1])
    z = r.normal(size=(6, 4))
    _, _, v = np.linalg.svd(x - x.mean(0), full_matrices=False)
    c = z - x.mean(0)
    assert kernel_novelty(lambda a, b: a @ b.T, x, keep=0.9)(z) == pytest.approx(((c - c @ v[:2].T @ v[:2]) ** 2).sum(1), abs=1e-8)
    far = isolation_forest(x)(np.vstack([x[:5], [[60, 60, 9, 9]]]))
    assert far[-1] > far[:5].max() and 0 < far.min() < far.max() < 1


def test_clusters():
    r = np.random.default_rng(1)
    truth = np.repeat([0, 1, 2], 20)
    x = np.array([[0, 0], [4, 0], [0, 4]])[truth] + 0.4 * r.normal(size=(60, 2))
    label = kernel_clusters(x @ x.T, 3)
    assert adjusted_rand(label, truth) == 1 and silhouette(x, truth) > 0.7
    # brute force: no other split of eight points is cheaper
    p = r.normal(size=(8, 2))
    cost = lambda l: sum(((p[l == c] - p[l == c].mean(0)) ** 2).sum() for c in (0, 1) if (l == c).any())
    best = min(cost(np.array([k >> i & 1 for i in range(8)])) for k in range(1, 255))
    assert cost(kernel_clusters(p @ p.T, 2, starts=30)) == pytest.approx(best)
    assert adjusted_rand([0, 0, 1, 1], [0, 0, 1, 2]) == pytest.approx(4 / 7) and adjusted_rand([0, 0, 1, 1], [1, 1, 0, 0]) == 1
    assert abs(np.mean([adjusted_rand(r.integers(3, size=60), truth) for _ in range(200)])) < 0.02
    s = cluster_study(x, 3, truth=truth, seeds=(0, 1, 2), starts=5)["table"]
    assert s["k-means"]["stability"] > 0.95 and s["k-means"]["agreement_with_truth"] > 0.95 and set(s) == {"quantum kernel", "RBF kernel", "k-means"} and len({v["kernel_entries"] for v in s.values()}) == 1


# ------------------------------------------------------------------ energies, samples, decisions
def test_neural_wave_function():
    r = neural_energy(5, 1.0, steps=250)
    assert r["exact"] <= r["energy"] + 1e-9 and r["energy"] < r["product_state"] and r["energy"] - r["exact"] < 0.02
    assert abs(r["sampled_energy"] - r["energy"]) < 5 * r["sampling_error"] + 1e-3 and r["gradient"]() < 1e-6 and r["exact"] - 1e-9 <= r["circuit"]["energy"]
    x, z = np.array([[0, 1], [1, 0]]), np.diag([1, -1])
    h = -np.kron(z, z) - 0.7 * (np.kron(x, np.eye(2)) + np.kron(np.eye(2), x))
    two = neural_energy(2, 0.7, steps=100)
    assert two["exact"] == pytest.approx(np.linalg.eigvalsh(h)[0]) and two["product_state"] >= two["exact"]
    assert neural_energy(3, 0.0, steps=50)["product_state"] == pytest.approx(-2)
    with pytest.raises(ValidationError):
        neural_energy(11, 1.0)


@pytest.mark.parametrize("kind", ["adversarial", "born", "boltzmann"])
def test_generators(kind):
    p = np.zeros(8)
    p[[0, 7]] = 0.45, 0.35
    p[[3, 4]] = 0.1
    r = np.random.default_rng(0)
    g = generator_study(r.choice(8, 600, p=p), r.choice(8, 600, p=p), 3, kind=kind, steps=120, seeds=(0, 1))
    t = g["table"]
    assert t["circuit"]["distance"] < t["independent bits"]["distance"] and t["the training data"]["distance"] < 0.1 and "experimental" in g["status"]
    assert t["autoregressive"]["distance"] < 0.2 and 0 <= t["circuit"]["diversity"] <= 3 and math.isfinite(t["circuit"]["distance_spread"])
    with pytest.raises(ValidationError):
        generator_study([0], [0], 7, kind=kind)


def test_autoregressive_is_a_distribution_and_exact_for_two_bits():
    k = np.repeat([0, 1, 2, 3], [40, 10, 20, 30])
    p = autoregressive(k, 2, decay=1e-9)
    assert p.sum() == pytest.approx(1) and p == pytest.approx([0.4, 0.1, 0.2, 0.3], abs=1e-4)


def test_tempered_sampler_against_exact_probabilities():
    m = BoltzmannMachine(4, quantum=False)
    w = np.r_[0.2, -0.1, 0, 0.3, np.array([1.5, -1, 0.5, 1.2, 0.3, -1.4])]
    p = m.probabilities(w)
    drawn = np.bincount(tempered_samples(w, 4, 5000), minlength=16) / 5000
    assert np.abs(drawn - p).sum() / 2 < 0.045
    with pytest.raises(ValidationError):
        tempered_samples(w[:5], 4, 10)


def test_policies():
    move = np.zeros((3, 2, 3))
    move[0, 0, 0] = move[0, 1, 1] = move[1, 1, 2] = move[1, 0, 0] = move[2, :, 2] = 1
    task = Task(move, [[0.1, 0], [0, 0], [1, 1]], discount=0.9)
    r = policy_study(task, steps=(3, 15, 40), episodes=10, length=12, seeds=(0, 1))
    t = r["table"]
    assert set(t) == {"circuit", "table policy", "Q-learning"} and r["episodes"] == [30, 150, 400] and all(max(v["value"]) <= r["best"] + 1e-9 and len(v["variance"]) == 3 for v in t.values())
    assert t["Q-learning"]["episodes_to_goal"] is not None and t["circuit"]["value"][-1] > r["random"]


def test_compression():
    r = np.random.default_rng(0)
    base = np.linalg.qr(r.normal(size=(8, 2)) + 1j * r.normal(size=(8, 2)))[0]
    c = r.normal(size=(30, 2)) + 1j * r.normal(size=(30, 2))
    s = (c / np.linalg.norm(c, axis=1, keepdims=True)) @ base.T
    [q] = compression_study(s, [1], steps=80, seeds=(0, 1))
    assert q["classical_projection"] == pytest.approx(1) and 0.5 < q["fidelity"] <= q["classical_projection"] + 1e-9 and q["numbers_per_state"]["projection"] == 4 and q["training_circuits"] > 0


def test_series_are_tested_forward_only():
    x, y = dataset("waves", 80)
    r = compare({"circuit": [("a", kernel_ridge(FidelityKernel(feature_map(6, qubits=3)), 1e-2))], "linear": [("b", linear())], "RBF": [("c", kernel_ridge(rbf()))]}, x, y, task="regression", time_order=True, seeds=(0, 1, 2))
    runs = [q for q in r["runs"] if q["family"] == "linear"]
    assert len({q["test_rows"] for q in runs}) == 3 and [q["rows"]["test"] for q in runs] == [8, 8, 8] and runs[0]["rows"]["train"] < runs[2]["rows"]["train"]
    import hashlib
    want = [hashlib.sha256(np.arange(a, a + 8).astype("<i8").tobytes()).hexdigest()[:16] for a in (56, 64, 72)]
    assert [q["test_rows"] for q in runs] == want
    assert recurrent_net(6).fit(task="regression", steps=5)(x, y, 0)(x).shape == (80,)
