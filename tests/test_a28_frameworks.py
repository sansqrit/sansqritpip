"""The same circuit in PyTorch, JAX, scikit-learn, Qiskit and PennyLane; each part runs where its package is installed."""
import io
import math
import pickle

import numpy as np
import pytest

from sansqrit.autodiff_a28 import _z, pullback
from sansqrit.errors import FeatureNotAvailableError, ValidationError
from sansqrit.families_a28 import echo_state, from_pennylane, from_qiskit, graph_study, image_study, reservoir, sequence_study, tensor_study, to_pennylane, to_qiskit, weisfeiler_lehman
from sansqrit.kernels_a28 import FidelityKernel, feature_map
from sansqrit.learn_a24 import Model, Turn, convolutional, graph_network, recurrent, reuploading
from sansqrit.study_a28 import dataset

MIX = Model("mix", 3, 5, 2, (Turn("Ry", (0,), 0, None, 0), Turn("CNOT", (0, 2)), Turn("RXX", (1, 2), 1), Turn("CRy", (2, 1), 2, 3, 1), Turn("CZ", (0, 1)), Turn("Rx", (2,), 4, None, None, 0.3), Turn("RYY", (0, 1), 0), Turn("Rz", (1,), 0), Turn("CRz", (0, 2), None, 1, 0), Turn("RZZ", (0, 1), None, None, 1), Turn("CRx", (1, 0), 4), Turn("Ry", (1,), None, None, None, 0.7)), (0, 2))
MODELS = [MIX, reuploading(2), convolutional(4), recurrent(3), graph_network(3)]


def values(model, x, w):
    return np.abs(model.states(x, w)) ** 2 @ _z(model, range(model.n_qubits)).T


def wide(jax):
    """64-bit numbers, under the name the installed version uses."""
    if hasattr(jax, "enable_x64"):
        return jax.enable_x64(True)
    from jax.experimental import enable_x64
    return enable_x64(True)


def numbers(model, rows=4, seed=0):
    r = np.random.default_rng(seed)
    return r.normal(size=(rows, model.n_features)), r.normal(size=model.n_weights)


# ------------------------------------------------------------------ PyTorch
def test_torch_layer():
    torch = pytest.importorskip("torch")
    from sansqrit.torch_a28 import QuantumLayer
    for m in MODELS:
        x, w = numbers(m)
        layer = QuantumLayer(m, weights=w, dtype=torch.float64)
        t = torch.tensor(x, requires_grad=True)
        out = layer(t)
        assert out.detach().numpy() == pytest.approx(values(m, x, w), abs=1e-13) and out.dtype == torch.float64
        assert torch.autograd.gradcheck(layer, (t,)) and torch.autograd.gradcheck(lambda v: torch.func.functional_call(layer, {"weight": v}, (t,)), (layer.weight,))
        assert layer(t.reshape(2, 2, -1)).shape == (2, 2, m.n_qubits) and layer(t[0]).shape == (m.n_qubits,)
    # 32-bit weights stay 32 bit
    small = QuantumLayer(MIX, seed=1)
    small(torch.zeros(2, 2)).sum().backward()
    assert small.weight.dtype == small.weight.grad.dtype == torch.float32
    # second derivatives, wrong inputs and other devices are refused, not approximated
    for power in (1, 2):
        with pytest.raises(FeatureNotAvailableError, match="first derivatives only"):
            torch.autograd.grad((layer(t) ** power).sum(), t, create_graph=True)
    for bad in (torch.zeros(2, 5), torch.zeros(2, 2, dtype=torch.int64), torch.zeros(2, 2, dtype=torch.complex64)):
        with pytest.raises(ValidationError):
            small(bad)
    with pytest.raises(FeatureNotAvailableError, match="CPU only"):
        small(torch.zeros(2, 2, device="meta"))
    with pytest.raises(ValidationError):
        QuantumLayer(MIX, weights=[1, 2])


def test_torch_training_and_saved_state():
    torch = pytest.importorskip("torch")
    from sansqrit.torch_a28 import QuantumLayer
    x, y = dataset("moons", 60)
    torch.manual_seed(0)
    make = lambda seed=0: torch.nn.Sequential(QuantumLayer(reuploading(2), seed=seed), torch.nn.Linear(2, 1))
    net, a, b = make(), torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    best, losses = torch.optim.Adam(net.parameters(), lr=0.05), []
    for _ in range(60):
        best.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(a)[:, 0], b)
        loss.backward(); best.step(); losses.append(loss.item())
    assert losses[-1] < 0.6 * losses[0]
    file = io.BytesIO()
    torch.save(net.state_dict(), file)
    file.seek(0)
    state, again = torch.load(file, weights_only=True), make(5)
    assert not torch.equal(again(a), net(a))
    again.load_state_dict(state)
    assert torch.equal(again(a), net(a))
    other = torch.nn.Sequential(QuantumLayer(reuploading(2, layers=3, entangle=False)), torch.nn.Linear(2, 1))
    assert other[0].weight.shape == net[0].weight.shape  # only the name of the circuit tells them apart
    with pytest.raises(ValidationError, match="another circuit"):
        other.load_state_dict(state)


# ------------------------------------------------------------------ JAX
def test_jax_functions():
    jax = pytest.importorskip("jax")
    from sansqrit.jax_a28 import jax_callback, jax_model
    with wide(jax):
        for m in MODELS:
            x, w = numbers(m, 3)
            want = values(m, x, w)
            g = np.random.default_rng(1).normal(size=want.shape)
            by_w, by_x = pullback(m, x, w, (g @ _z(m, range(m.n_qubits))) * m.states(x, w))
            for f in (jax_model(m), jax_callback(m)):
                assert np.asarray(f(w, x)) == pytest.approx(want, abs=1e-12) and np.asarray(f(w, x[0])) == pytest.approx(want[0], abs=1e-12)
                a, b = jax.grad(lambda v, u: (g * f(v, u)).sum(), (0, 1))(w, x)
                assert np.asarray(a) == pytest.approx(by_w, abs=1e-11) and np.asarray(b) == pytest.approx(by_x, abs=1e-11)
            dw, dx = np.random.default_rng(2).normal(size=w.shape), np.random.default_rng(3).normal(size=x.shape)
            slopes = [jax.jvp(f, (w, x), (dw, dx))[1] for f in (jax_model(m), jax_callback(m, rule="jvp"))]
            h = 1e-6
            assert np.asarray(slopes[0]) == pytest.approx((values(m, x + h * dx, w + h * dw) - values(m, x - h * dx, w - h * dw)) / (2 * h), abs=1e-7) and np.asarray(slopes[1]) == pytest.approx(np.asarray(slopes[0]), abs=1e-11)
    out = jax_model(MIX)(np.zeros(5, "f4"), np.zeros((2, 2), "f4"))
    assert out.dtype == np.float32
    with pytest.raises(ValidationError):
        jax_model(MIX)(np.zeros(4), np.zeros((2, 2)))
    with pytest.raises(ValidationError):
        jax_callback(MIX, rule="both")


def test_jax_transformations_are_reported():
    jax = pytest.importorskip("jax")
    from sansqrit.jax_a28 import jax_callback, jax_model, transformations
    x, w = numbers(MIX, 3)
    with wide(jax):
        native, vjp, jvp = (transformations(f, w, x) for f in (jax_model(MIX), jax_callback(MIX), jax_callback(MIX, rule="jvp")))
    works = lambda r: {k for k, v in r.items() if v["works"]}
    assert works(native) == set(native) and len(native) == 8
    assert works(vjp) == set(native) - {"jvp", "hessian"} and works(jvp) == set(native) - {"grad", "jit of grad", "hessian"}
    assert all(v["reason"] for r in (vjp, jvp) for v in r.values() if not v["works"])
    for r in (vjp, jvp):
        for k in works(r):
            assert r[k]["value"] == pytest.approx(native[k]["value"], abs=1e-10), k


# ------------------------------------------------------------------ scikit-learn
def test_estimator_checks():
    pytest.importorskip("sklearn")
    from sklearn.utils.estimator_checks import check_estimator
    from sansqrit.sklearn_a28 import QuantumClassifier, QuantumRegressor
    for e in (QuantumClassifier(qubits=2, layers=1, steps=60, rate=0.1), QuantumRegressor(qubits=2, layers=2, steps=100, rate=0.1)):
        done = check_estimator(e, on_skip=None)
        bad = [r["check_name"] for r in done if r["status"] not in ("passed", "skipped")]
        assert not bad and sum(r["status"] == "passed" for r in done) > 30, bad


def test_pipeline_search_and_no_leakage():
    pytest.importorskip("sklearn")
    from sklearn.model_selection import GridSearchCV, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sansqrit.sklearn_a28 import QuantumClassifier, QuantumRegressor
    x, y = dataset("moons", 80)
    names = np.array(["no", "yes"])[y.astype(int)]
    e = QuantumClassifier(qubits=2, layers=2, steps=50, rate=0.1, random_state=0)
    assert cross_val_score(make_pipeline(StandardScaler(), e), x, names, cv=4).mean() > 0.8
    s = GridSearchCV(make_pipeline(StandardScaler(), e), {"quantumclassifier__layers": [1, 2]}, cv=3).fit(x, names)
    assert set(s.best_params_) == {"quantumclassifier__layers"} and set(s.predict(x)) <= {"no", "yes"}
    # everything that is fitted comes from the training rows: strange test rows change nothing
    a = e.fit(x[:60], names[:60])
    assert a.center_ == pytest.approx(x[:60].mean(0)) and a.spread_ == pytest.approx(x[:60].std(0))
    before = a.predict_proba(x[60:])
    a.predict(1e3 * x)
    assert np.array_equal(before, pickle.loads(pickle.dumps(a)).predict_proba(x[60:])) and before.sum(1) == pytest.approx(1)
    # labels without any relation to the rows stay near chance
    noise = np.random.default_rng(0)
    assert abs(cross_val_score(e, noise.normal(size=(120, 3)), noise.integers(2, size=120), cv=4).mean() - 0.5) < 0.2
    with pytest.raises(ValueError, match="binary"):
        e.fit(x, np.arange(80) % 3)
    cx, cy = dataset("curve", 80)
    assert QuantumRegressor(steps=100, rate=0.1, random_state=0).fit(cx, 100 + 5 * cy).score(cx, 100 + 5 * cy) > 0.5
    assert SVC(kernel=FidelityKernel(feature_map(2))).fit(x[:60], y[:60]).score(x[60:], y[60:]) > 0.7


# ------------------------------------------------------------------ Qiskit and PennyLane
@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.name)
def test_qiskit_exchange(model):
    qiskit = pytest.importorskip("qiskit")
    from qiskit.quantum_info import Statevector
    d = to_qiskit(model)
    x, w = numbers(model, 2)
    run = lambda row, v: Statevector(d["circuit"].assign_parameters(d["values"](v, row))).expectation_value(d["observable"]).real
    assert [run(row, w) for row in x] == pytest.approx(model.predict(x, w), abs=1e-10)
    h, g = 1e-6, []
    for e in np.eye(model.n_weights) * h:
        g.append(sum(run(row, w + e) - run(row, w - e) for row in x) / (2 * h))
    assert model.gradient(x, w, np.tile(model._z, (2, 1))) == pytest.approx(np.array(g), abs=1e-7)
    back = from_qiskit(d["circuit"], d["weights"], d["features"], model.readout)
    assert back.turns == model.turns and back.predict(x, w) == pytest.approx(model.predict(x, w), abs=1e-14)


def test_qiskit_reports_every_unsupported_part():
    pytest.importorskip("qiskit")
    from qiskit.circuit import ParameterVector, QuantumCircuit
    w, x = ParameterVector("w", 2), ParameterVector("x", 2)
    c = QuantumCircuit(2, 1)
    c.ry(w[0] + w[1] * x[0] + 0.5, 0); c.barrier(); c.h(0); c.rx(2 * w[0], 1); c.ry(w[0] * w[1], 0); c.rz(x[0] + x[1], 0); c.rz(x[0].sin(), 0); c.cx(0, 1, ctrl_state=0); c.measure(0, 0)
    with pytest.raises(ValidationError) as e:
        from_qiskit(c, w, x, (0,))
    text = str(e.value)
    assert text.startswith("7 unsupported parts") and all(f"operation {k}:" in text for k in (2, 3, 4, 5, 6, 7, 8)) and "operation 0:" not in text


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.name)
def test_pennylane_exchange(model):
    qml = pytest.importorskip("pennylane")
    from pennylane import numpy as pnp
    f = to_pennylane(model)
    x, w = numbers(model, 2)
    assert [float(f(w, row)) for row in x] == pytest.approx(model.predict(x, w), abs=1e-10)
    g = sum(np.asarray(qml.grad(f, argnums=0)(pnp.array(w, requires_grad=True), row)) for row in x)
    assert model.gradient(x, w, np.tile(model._z, (2, 1))) == pytest.approx(g, abs=1e-9)
    tape = qml.workflow.construct_tape(f)(w, x[0])
    back, angles = from_pennylane(tape)
    assert back.predict(np.zeros((1, 0)), angles)[0] == pytest.approx(model.predict(x[:1], w)[0], abs=1e-12)


def test_pennylane_reports_every_unsupported_part():
    qml = pytest.importorskip("pennylane")
    tape = qml.tape.QuantumScript([qml.RX(0.1, 0), qml.Hadamard(1), qml.Rot(1, 2, 3, wires=0)], [qml.expval(qml.X(0))])
    with pytest.raises(ValidationError) as e:
        from_pennylane(tape)
    assert "3 unsupported parts" in str(e.value) and "Hadamard" in str(e.value) and "Rot" in str(e.value)


def test_missing_packages_are_named():
    import importlib.util
    for package, use in (("qiskit", lambda: to_qiskit(MIX)), ("pennylane", lambda: to_pennylane(MIX)), ("torch", lambda: __import__("sansqrit.torch_a28")), ("jax", lambda: __import__("sansqrit.jax_a28")), ("sklearn", lambda: __import__("sansqrit.sklearn_a28"))):
        if importlib.util.find_spec(package) is None:
            with pytest.raises(FeatureNotAvailableError, match="pip install"):
                use()


# ------------------------------------------------------------------ studies
def test_weisfeiler_lehman_kernel():
    pairs = [(a, b) for a in range(6) for b in range(a + 1, 6)]
    graph = lambda edges: np.concatenate([np.zeros(6), [float(p in edges or p[::-1] in edges) for p in pairs]])
    ring = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5)]
    move = np.random.default_rng(0).permutation(6)
    k = weisfeiler_lehman(6)
    triangles = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]
    star = [(0, j) for j in range(1, 6)]
    m = k(*[np.array([graph(ring), graph([(move[a], move[b]) for a, b in ring]), graph(triangles), graph(star)])] * 2)
    assert m[0, 1] == pytest.approx(1) and m[0, 2] == pytest.approx(1)  # known limit: two triangles look like a ring of six
    assert m[0, 3] < 0.9 and np.linalg.eigvalsh(m).min() > -1e-12
    # by hand, one round, star against ring: patterns "" six times each, then degrees 5 and 1 against 2
    one = weisfeiler_lehman(6, rounds=1)(graph(star)[None], graph(ring)[None])[0, 0]
    assert one == pytest.approx(36 / math.sqrt((36 + 1 + 25) * (36 + 36)))


def test_image_study():
    x, y = dataset("bars", 48)
    r = image_study(x, y, steps=25, seeds=(0, 1), draws=40)
    assert set(r["table"]) == {"quantum convolutional network", "convolutional network", "logistic regression"} and set(r["parameters"].values()) == {24, 16}  # 22 angles, and a trained slope and offset
    t = r["trainability"]
    assert t["convolutional"]["halving"] > t["layers on all qubits, as deep as wide"]["halving"]
    assert len({q["test_rows"] for q in r["runs"]}) == 2  # the same rows for every family


def test_sequence_study_never_looks_ahead():
    x, y = dataset("waves", 80)
    r = sequence_study(x, y, steps=25, seeds=(0, 1))
    assert len(r["table"]) == 5 and r["table"]["linear"]["rmse"] < r["last_value_rmse"]
    # changing the future must not change a forecast made before it
    for fit in (reservoir(3), echo_state(6)):
        f = fit(x[:50], y[:50], 0)
        assert f(x[50:52]) == pytest.approx(f(x[50:])[:2], abs=1e-12)
    early = lambda v: reservoir(3)(v[:50], y[:50], 0)(x[50:52])
    z = x.copy(); z[60:] = 99
    assert early(z) == pytest.approx(early(x), abs=0)


def test_graph_and_tensor_studies():
    x, y = dataset("graphs", 60)
    r = graph_study(x, y, 5, steps=25, seeds=(0, 1))
    assert set(r["table"]) == {"quantum graph network", "graph neural network", "Weisfeiler-Lehman kernel"} and r["table"]["Weisfeiler-Lehman kernel"]["auc"] > 0.6
    x, y = dataset("rings", 60)
    t = tensor_study(x, y, steps=25, seeds=(0, 1))
    assert "classical" in t["calculation"] and len(t["parameters"]) == 4 and len(set(t["trials_per_family"].values())) == 1
