"""Alpha 37: learning with one call, ways to load data, honest comparisons, and the same circuit in several frameworks."""
import importlib.util
import math

import numpy as np
import pytest

from sansqrit.automl_a37 import AutoQML, BasisKernel, benchmark, embed, encoding_study, kernel_errors, same_in_all_frameworks
from sansqrit.autodiff_a28 import shift_rule
from sansqrit.errors import ResourceLimitExceeded, SansqritRuntimeError, SecurityError, ValidationError
from sansqrit.families_a28 import tensor_study
from sansqrit.generative_a24 import descend, exact_metric, metric_from_shots
from sansqrit.kernels_a28 import feature_map
from sansqrit.learn_a24 import Model, Turn, reuploading
from sansqrit.modelops_a28 import ModelRegistry, Predictor, serve_stream
from sansqrit.study_a28 import dataset
from sansqrit.train_a28 import shot_training, transfer_study

HAS = {m: importlib.util.find_spec(m) is not None for m in ("torch", "jax", "pennylane", "tensorflow", "qiskit", "sklearn")}


# ---------------------------------------------------------------- loading rows
def test_embeddings_hold_what_they_say():
    x = np.array([[3.0, 0, 4], [1, -2, 2]])
    a = embed(x, "amplitude")
    assert a.qubits == 2 and a.lost == pytest.approx([5, 3]) and a.report["filled_with_zeros"] == 1
    for c, r in zip(a.circuits, x):
        s = c.statevector()
        want = np.append(r, 0) / np.linalg.norm(r)
        assert np.linalg.norm(s) == pytest.approx(1, abs=1e-12) and abs(np.vdot(want, s)) == pytest.approx(1, abs=1e-12)
    a = embed(x, "angle")
    for c, r in zip(a.circuits, x):
        p = np.abs(c.statevector()) ** 2
        z = [p @ (1.0 - 2 * (np.arange(8) >> q & 1)) for q in range(3)]
        assert z == pytest.approx(np.cos(r).tolist(), abs=1e-12)
    b = embed([[0.0, 5, 7], [2.2, 7, 1]], "basis", bits=3, low=0, high=7)
    assert b.qubits == 9 and int(np.argmax(np.abs(b.circuits[0].statevector()))) == 0 | 5 << 3 | 7 << 6 and b.lost == pytest.approx([0, 0.2])
    m = reuploading(2, qubits=2, layers=3)
    w = np.random.default_rng(0).normal(size=m.n_weights)
    r = embed([[0.4, -0.9]], "reupload", layers=3, weights=w)
    assert np.abs(r.circuits[0].statevector() - m.states([[0.4, -0.9]], w)[0]).max() < 1e-12


def test_wrong_shapes_and_rows_without_a_direction_are_refused():
    for rows, kind, options in ((np.zeros((2, 3)), "amplitude", {}), ([[1, math.nan]], "angle", {}), ([1, 2, 3], "angle", {}), ([[1, 2], [3]], "angle", {}), ([[2.0]], "basis", {}), ([[0.5]], "basis", {"bits": 0}), ([[1.0]], "waves", {}), ([[0.1, 0.2]], "reupload", {"weights": [1.0]})):
        with pytest.raises(ValidationError):
            embed(rows, kind, **options)
    for rows, kind in ((np.ones((1, 21)), "angle"), (np.ones((1, 5000)), "amplitude"), (np.ones((1, 61)), "basis"), (np.ones((10_001, 1)), "angle")):
        with pytest.raises(ResourceLimitExceeded):
            embed(rows, kind)
    # Not even a very small row loses its direction.
    assert abs(embed([[1e-100, 1e-100]], "amplitude").circuits[0].statevector()[0]) == pytest.approx(2 ** -0.5)


def test_three_ways_of_loading_are_compared_with_equal_trials():
    x, y = dataset("moons", 100, seed=2)
    r = encoding_study(x, y, seeds=(0, 1))
    assert set(r["table"]) == {"angle", "basis", "amplitude", "repeated angles", "RBF kernel"}
    v = {k: t["auc"] for k, t in r["table"].items()}
    assert v["repeated angles"] > v["angle"] - 0.05 and v["amplitude"] < v["angle"]  # amplitudes forget the length of a row, which these data need
    assert all(c.split(",")[0] in ("angle", "repeated", "basis", "amplitude") for c in r["chosen"]) and len(r["chosen"]) == 2
    assert r["cost"]["basis"]["qubits"] == 4 and r["cost"]["amplitude"]["qubits"] == 1 and r["cost"]["repeated angles"]["two_qubit_gates"] > 0
    k = BasisKernel(2, 0, 3)
    assert k(np.array([[0.1, 2.9]]), np.array([[0, 3], [1, 3]])).tolist() == [[1.0, 0.0]]


# ---------------------------------------------------------------- kernels
def test_kernel_errors_fall_with_shots_and_landmarks():
    x, y = dataset("moons", 60, seed=2)
    r = kernel_errors(feature_map(2, layers=2), x, y, shots=(100, 10_000), landmarks=(3, 15), seeds=(0, 1), ridge=1.0)
    t = {(v["way"], v["size"]): v for v in r["table"]}
    exact, few, many = t["exact", None], t["measured", 100], t["measured", 10_000]
    assert exact["largest_error"] == exact["prediction_change"] == 0 and exact["smallest_eigenvalue"] > -1e-9
    assert few["relative_error"] > 5 * many["relative_error"] and few["prediction_change"] > many["prediction_change"] and many["shots"] == 100 * few["shots"]
    assert few["smallest_eigenvalue"] < -0.1 and t["measured and repaired", 100]["smallest_eigenvalue"] > -1e-9
    assert t["landmarks", 3]["relative_error"] > t["landmarks", 15]["relative_error"] and t["landmarks", 15]["pairs"] == 42 * 15
    # The size of the errors: 1/sqrt(shots) times sqrt(F(1 - F)) is at most 0.05 for 100 shots.
    assert 0.05 < few["largest_error"] < 0.3


# ---------------------------------------------------------------- one call, and honest comparisons
def test_one_call_trains_chooses_and_scores_on_rows_kept_back():
    x, y = dataset("moons", 120, seed=2)
    m = AutoQML(max_qubits=2, trials=2, steps=40, seeds=(0, 1)).fit(x, y)
    r = m.report
    assert r["rows"] == {"seen": 96, "kept_back": 24} and r["score"]["auc"] > 0.9 > r["constant_answer"]["auc"] and set(r["table"]) >= {"trained circuit", "quantum kernel", "RBF kernel", "logistic regression", "small network"}
    assert set(r["refused"]) == set(r["table"]) - {r["family"]} and all(r["refused"].values()) and set(r["trials_per_family"].values()) == {2}
    p = m.predict(x)
    assert p.shape == (120,) and 0 <= p.min() and p.max() <= 1 and "Chosen: " + r["family"] in m.summary() and "kept back" in m.summary()
    again = AutoQML(max_qubits=2, trials=2, steps=40, seeds=(0, 1)).fit(x, y)
    assert np.array_equal(again.predict(x), p) and again.report["runs"][0]["chosen"] == r["runs"][0]["chosen"]


def test_rows_kept_back_change_the_score_and_nothing_else():
    x, _ = dataset("moons", 60, seed=1)
    y = np.sin(x[:, 0]) + 0.3 * x[:, 1]
    make = lambda t: AutoQML("regression", max_qubits=2, trials=1, steps=20, seeds=(0, 1)).fit(x, t)
    a = make(y)
    other = y.copy()
    other[a.report["kept_back_rows"]] += 5
    b = make(other)
    assert b.report["kept_back_rows"] == a.report["kept_back_rows"] and len(a.report["kept_back_rows"]) == 12
    assert np.array_equal(a.predict(x), b.predict(x)) and b.report["table"] == a.report["table"] and b.report["family"] == a.report["family"]
    assert b.report["score"]["rmse"] > a.report["score"]["rmse"] + 4


def test_one_call_for_numbers_and_wrong_input():
    x, _ = dataset("moons", 60, seed=1)
    m = AutoQML("regression", max_qubits=2, trials=1, steps=30, seeds=(0, 1)).fit(x, np.sin(x[:, 0]) + 0.3 * x[:, 1])
    assert m.report["metric"] == "rmse" and m.report["score"]["rmse"] < 0.5 * m.report["constant_answer"]["rmse"]
    with pytest.raises(SansqritRuntimeError):
        AutoQML().predict(x)
    for bad in (lambda: AutoQML("sorting"), lambda: AutoQML(seeds=(0,)), lambda: AutoQML().fit(x, np.ones(60)), lambda: AutoQML().fit(x[:10], np.arange(10) % 2), lambda: m.predict([[1.0]]), lambda: m.predict([[math.inf, 0]])):
        with pytest.raises(ValidationError):
            bad()


def test_benchmark_reports_losses_and_needs_three_seeds():
    """Two classes that a straight line separates: the circuit with one qubit loses, and the report says so."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(160, 6))
    y = (x @ [1, -1, 1, -1, 1, 1] > 0).astype(float)
    r = benchmark({"straight line": (x, y)}, max_qubits=1, trials=1, steps=30)
    assert r["losses"] >= 1 and r["wins"] == 0 and r["losses"] + r["no_clear_difference"] == 2 and "loss" in r["text"] and r["seeds"] == [0, 1, 2]
    assert all(v["interval"][0] <= v["gain"] <= v["interval"][1] and len(v["history_sha256"]) == 64 for v in r["rows"])
    for seeds in ((0,), (0, 1), (0, 0, 1)):
        with pytest.raises(ValidationError, match="seeds"):
            benchmark({"a": (x, y)}, seeds=seeds)


# ---------------------------------------------------------------- frameworks
def test_all_installed_frameworks_train_to_the_same_circuit():
    x, y = dataset("moons", 12, seed=2)
    r = same_in_all_frameworks(reuploading(2, qubits=2, layers=2), x, 2 * y - 1, steps=3)
    assert set(r["frameworks"]) | set(r["missing"]) == {"numpy", "torch", "jax", "pennylane"} and all(r["missing"].values())
    assert {k for k in ("torch", "jax", "pennylane") if HAS[k]} <= set(r["frameworks"])
    assert r["largest_difference"] < 1e-9
    w = r["frameworks"]["numpy"]["weights"]
    assert np.abs(w - np.random.default_rng(0).normal(0, 0.5, len(w))).max() > 1e-3  # training did move them
    with pytest.raises(ValidationError):
        same_in_all_frameworks(reuploading(2), x, y, only=["mxnet"])


@pytest.mark.skipif(not HAS["torch"], reason="needs PyTorch")
def test_torch_layer_trains_a_classifier_and_its_file_holds_it(tmp_path):
    import torch

    from sansqrit.torch_a28 import QuantumLayer
    x, y = dataset("moons", 120, seed=3)
    a, b = torch.tensor(x), torch.tensor(y)[:, None]
    m = reuploading(2, qubits=2, layers=2)

    def net(first):
        return torch.nn.Sequential(first, torch.nn.Linear(2, 1, dtype=torch.float64))

    def train(n):
        opt, f = torch.optim.Adam(n.parameters(), lr=0.1), torch.nn.BCEWithLogitsLoss()
        for _ in range(80):
            opt.zero_grad()
            f(n(a[:80]), b[:80]).backward()
            opt.step()
        return float(((n(a[80:]) > 0) == (b[80:] > 0.5)).double().mean())
    torch.manual_seed(0)
    q = net(QuantumLayer(m, dtype=torch.float64))
    score, line = train(q), train(net(torch.nn.Identity()))
    assert score > 0.85 and score >= line - 0.05  # next to logistic regression on the same rows
    layer = q[0]
    out = layer(a[:3])
    out.sum().backward()
    layer.weight.grad = None
    layer(a[:3]).sum().backward()
    w = layer.weight.detach().numpy()
    z = lambda v: sum((np.abs(m.states(x[:3], v)) ** 2 @ (1.0 - 2 * (np.arange(4) >> q & 1))).sum() for q in range(2))
    step = [(z(w + 1e-5 * e) - z(w - 1e-5 * e)) / 2e-5 for e in np.eye(len(w))]
    assert np.abs(layer.weight.grad.numpy() - step).max() < 1e-8
    torch.save(q.state_dict(), tmp_path / "net.pt")
    again = net(QuantumLayer(m, seed=9, dtype=torch.float64))
    again.load_state_dict(torch.load(tmp_path / "net.pt", weights_only=True))
    assert torch.equal(again(a), q(a))


@pytest.mark.skipif(not HAS["jax"], reason="needs JAX")
def test_jax_batches_and_derivatives_equal_single_rows():
    import jax

    jax.config.update("jax_enable_x64", True)
    from sansqrit.jax_a28 import jax_model
    m = reuploading(2, qubits=2, layers=2)
    rng = np.random.default_rng(0)
    x, w = rng.normal(size=(7, 2)), rng.normal(size=m.n_weights)
    f = jax_model(m, qubits=[0])
    one = np.stack([f(w, r) for r in x])
    assert np.abs(np.asarray(jax.vmap(f, (None, 0))(w, x)) - one).max() < 1e-13 and np.abs(np.asarray(jax.jit(f)(w, x)) - one).max() < 1e-13
    assert np.abs(one[:, 0] - m.predict(x, w)).max() < 1e-13
    g = np.asarray(jax.vmap(jax.grad(lambda w, r: f(w, r)[0]), (None, 0))(w, x))
    want = np.stack([m.gradient(r[None], w, m._z[None]) for r in x])
    assert np.abs(g - want).max() < 1e-12


def _keras():
    pytest.importorskip("tensorflow")
    import keras

    from sansqrit.keras_a37 import CircuitLayer, tensorflow_model
    return keras, CircuitLayer, tensorflow_model


def test_tensorflow_function_equals_the_simulator_with_all_gates():
    keras, _, tensorflow_model = _keras()
    import tensorflow as tf
    gates = ("Rx", "Ry", "Rz", "RXX", "RYY", "RZZ", "CRx", "CRy", "CRz")
    turns = [Turn("Ry", (q,), feature=q % 2, offset=0.4) for q in range(3)]
    for k, g in enumerate(gates):
        turns += [Turn(g, (k % 3,) if len(g) == 2 else (k % 3, (k + 1) % 3), k, k + 9 if k % 2 else None, 0 if k % 2 else None, 0.1), Turn("CNOT", (k % 3, (k + 2) % 3)), Turn("CZ", (0, 1))]
    m = Model("all gates", 3, 18, 2, tuple(turns), (0, 1, 2))
    rng = np.random.default_rng(1)
    x, w = rng.normal(size=(4, 2)), rng.normal(size=18)
    f = tensorflow_model(m)
    v = tf.Variable(w)
    with tf.GradientTape(persistent=True) as outer:
        with tf.GradientTape() as tape:
            y = tf.reduce_sum(tf.reduce_mean(tf.function(f)(v, tf.constant(x)), 1))
        g = tape.gradient(y, v)
        first = tf.convert_to_tensor(g)[4]
    assert abs(float(y) - m.predict(x, w).sum()) < 1e-12
    assert np.abs(tf.convert_to_tensor(g).numpy() - m.gradient(x, w, np.broadcast_to(m._z, (4, 8)))).max() < 1e-12
    second = tf.convert_to_tensor(outer.gradient(first, v)).numpy()
    d = 1e-5 * np.eye(18)[7]
    want = (m.gradient(x, w + d, np.broadcast_to(m._z, (4, 8)))[4] - m.gradient(x, w - d, np.broadcast_to(m._z, (4, 8)))[4]) / 2e-5
    assert abs(second[7] - want) < 1e-7
    with pytest.raises(ValidationError):
        f(tf.constant(w, tf.float32), tf.constant(x))


def test_keras_layer_trains_and_survives_saving(tmp_path):
    keras, CircuitLayer, _ = _keras()
    keras.utils.set_random_seed(0)
    x, y = dataset("moons", 120, seed=3)
    m = reuploading(2, qubits=2, layers=2)
    net = keras.Sequential([keras.Input((2,)), CircuitLayer(m, seed=1), keras.layers.Dense(1)])
    line = keras.Sequential([keras.Input((2,)), keras.layers.Dense(1)])
    score = {}
    for name, n in (("circuit", net), ("straight line", line)):
        n.compile(keras.optimizers.Adam(0.1), keras.losses.BinaryCrossentropy(from_logits=True))
        h = n.fit(x[:80], y[:80], epochs=40, batch_size=20, verbose=0, shuffle=False).history["loss"]
        score[name] = float(np.mean((n.predict(x[80:], verbose=0)[:, 0] > 0) == y[80:]))
        assert h[-1] < h[0]
    assert score["circuit"] > 0.85 and score["circuit"] >= score["straight line"] - 0.05
    net.save(tmp_path / "net.keras")
    again = keras.models.load_model(tmp_path / "net.keras")
    assert again.layers[0].circuit == m and np.array_equal(again.predict(x, verbose=0), net.predict(x, verbose=0))
    again.fit(x[:80], y[:80], epochs=1, verbose=0)  # the loaded model can go on
    w = np.asarray(net.layers[0].angles, dtype=float)
    want = np.abs(m.states(x, w)) ** 2 @ np.array([1.0 - 2 * (np.arange(4) >> q & 1) for q in range(2)]).T
    assert np.abs(np.asarray(net.layers[0](x.astype("float32"))) - want).max() < 1e-5
    with pytest.raises(ValidationError):
        CircuitLayer({"name": "broken"})


def test_keras_layer_says_what_is_missing():
    if HAS["tensorflow"]:
        pytest.skip("TensorFlow is installed")
    with pytest.raises(Exception, match=r"sansqrit\[tensorflow\]"):
        import sansqrit.keras_a37  # noqa: F401


# ---------------------------------------------------------------- methods that were there, held to these rows' criteria
def test_measured_metric_gives_nearly_the_same_small_steps_at_a_counted_price():
    m = Model("chain", 3, 6, 0, (*(Turn("Ry", (q,), q) for q in range(3)), Turn("CZ", (0, 1)), Turn("CZ", (1, 2)), *(Turn("Rx", (q,), 3 + q) for q in range(3))), (0,))
    w = np.random.default_rng(1).normal(0, 0.8, 6)
    d = np.array([bin(k).count("1") for k in range(8)], dtype=float)
    exact = exact_metric(m, [], w)
    few, many = metric_from_shots(m, [], w, shots=500, seed=2), metric_from_shots(m, [], w, shots=50_000, seed=2)
    size = lambda r: np.abs(np.asarray(r["metric"]) - exact).max()
    assert size(many) < size(few) and size(many) < 0.01
    a = descend(m, [], w, d, natural=True, steps=8, rate=0.05)
    b = descend(m, [], w, d, natural=True, steps=8, rate=0.05, shots=20_000)
    plain = descend(m, [], w, d, natural=False, steps=8, rate=0.05)
    assert np.abs(np.array(a["losses"]) - b["losses"]).max() < 0.03 and a["losses"][-1] < a["losses"][0]
    # Four shifted overlaps for each of the 21 pairs of weights, and for the diagonal, in each of 8 steps.
    assert a["metric_shots"] == plain["metric_shots"] == 0 and b["metric_shots"] % (8 * 20_000) == 0 and 21 <= b["metric_shots"] // (8 * 20_000) <= 84
    assert min(b["losses"]) >= b["classical_optimum"]


def test_adjoint_equals_the_shift_rule_and_memory_is_traded_for_accuracy():
    from sansqrit.quantum.observables import PauliSum
    from sansqrit.traingrad_a37 import _layers, train_gradient
    m = reuploading(1, qubits=3, layers=2)
    w, x = np.random.default_rng(0).normal(size=m.n_weights), np.array([[0.7]])
    slopes = shift_rule(m, x, w)
    slopes = np.asarray(slopes["gradient"] if isinstance(slopes, dict) else slopes[0] if isinstance(slopes, tuple) else slopes)
    assert np.abs(slopes.reshape(-1)[:m.n_weights] - m.gradient(x, w, m._z[None])).max() < 1e-12
    c, h = _layers(10, 3), PauliSum(10, {"ZZ" + "I" * 8: 1.0})
    v = [0.3, 0.2, 0.5, 0.4, 0.1, 0.6]
    back, kept = train_gradient(c, h, v), train_gradient(c, h, v, keep=True)
    assert np.abs(back.gradient - kept.gradient).max() < 1e-9
    assert kept.report["bytes"] > 3 * back.report["bytes"] and kept.gradient_error.max() <= back.gradient_error.max()


def test_shots_grow_only_when_they_are_needed():
    x, y = dataset("moons", 30, seed=1)
    m = reuploading(2, qubits=2, layers=1)
    a, b = (shot_training(m, x, 1.6 * y - 0.8, budget=300_000, adaptive=k, seed=1) for k in (True, False))
    for r in (a, b):
        assert r["shots_used"] == r["history"][-1]["used"] <= 300_000 and r["loss"] == pytest.approx(np.mean((m.predict(x, r["weights"]) - (1.6 * y - 0.8)) ** 2))
    grown = [h["shots"] for h in a["history"]]
    assert grown[0] == 20 < grown[-1] and grown == sorted(grown) and {h["shots"] for h in b["history"]} == {20}
    noisy = lambda r: np.mean([h["noise"] > h["length"] for h in r["history"]])
    assert noisy(a) < noisy(b) or a["history"][-1]["noise"] < b["history"][-1]["noise"]
    start = np.mean((m.predict(x, np.zeros(m.n_weights)) - (1.6 * y - 0.8)) ** 2)
    assert a["loss"] < start and b["loss"] < start


def test_transfer_has_the_same_split_a_classical_head_and_several_seeds():
    x, y = dataset("moons", 420, seed=1)
    t = transfer_study((x[:360], y[:360]), (x[360:], y[360:]), steps=30, seeds=(0, 1, 2))
    assert set(t["table"]) == {"circuit head", "classical head", "circuit head, untrained body", "classical head, untrained body", "network from scratch"} and t["seeds"] == [0, 1, 2]
    rows = {s: {r["test_rows"] for r in t["runs"] if r["seed"] == s} for s in t["seeds"]}
    assert all(len(v) == 1 for v in rows.values()) and len(set.union(*rows.values())) == 3  # one split for all methods, another for each seed
    assert abs(t["trained_numbers"]["circuit head"] - t["trained_numbers"]["classical head"]) <= 1 and t["verdict"] in ("no clear difference", "worse", "better")


def test_tensor_network_and_network_are_compared_by_accuracy_and_size():
    x, y = dataset("moons", 80, seed=1)
    r = tensor_study(x, y, steps=20, seeds=(0, 1))
    assert {"tensor network", "neural network", "RBF kernel", "linear"} == set(r["table"])
    sizes = [t["parameters"] for run in r["runs"] if run["family"] == "tensor network" for t in run["trials"]]
    assert all(s and 8 * s < 1e5 for s in sizes) and all(math.isfinite(v["accuracy"]) for v in r["table"].values())


def test_a_registered_model_can_be_made_again(tmp_path):
    x, y = dataset("moons", 60, seed=1)
    train = lambda: Predictor.train(reuploading(2, qubits=2, layers=1), x, y, steps=20, seed=4)
    first = train()
    registry = ModelRegistry(tmp_path)
    digest = registry.add("1.0", first, evidence={"accuracy": 0.9, "seed": 4}, by="maker")
    loaded = ModelRegistry(tmp_path).load("1.0")
    assert np.array_equal(loaded.predict(x), first.predict(x))
    second = ModelRegistry(tmp_path / "other")
    (tmp_path / "other").mkdir(exist_ok=True)
    assert second.add("1.0", train(), evidence={"seed": 4}, by="maker") == digest  # training again gives the same file
    f = tmp_path / "1.0.model.json"
    f.write_text(f.read_text(encoding="utf-8").replace("0", "1", 1), encoding="utf-8")
    with pytest.raises(SecurityError):
        registry.load("1.0")


def test_replayed_events_get_an_answer_before_the_deadline():
    import time
    events = [np.full((1, 2), k / 10) for k in range(6)]

    def main(b):
        if abs(b[0, 0] - 0.2) < 1e-9:
            time.sleep(0.6)
        return float(b.sum())
    runs = [list(serve_stream(events, main, lambda b: -1.0, deadline=0.25)) for _ in range(2)]
    for r in runs:
        assert [v["batch"] for v in r] == list(range(6)) and all(v["seconds"] < 0.55 for v in r)
        assert r[2]["method"] == "fallback" and r[2]["values"] == -1.0 and r[2]["reason"] and r[0]["method"] == "main" and r[0]["values"] == 0.0
        assert all(v["values"] == (float(e.sum()) if v["method"] == "main" else -1.0) for v, e in zip(r, events))
