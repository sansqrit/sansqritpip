"""The comparison itself is tested: metrics, splits, leaks, equal trials, and that every network learns."""
import math

import numpy as np
import pytest

from sansqrit.autodiff_a28 import check_gradient
from sansqrit.errors import ValidationError
from sansqrit.learn_a24 import convolutional, graph_network, recurrent, reuploading
from sansqrit.study_a28 import (auc, average_precision, calibration_error, circuit_net, classical_families, classification_metrics, compare, constant, conv_net, dataset, false_positives_at, graph_net, hybrid_net, kernel_ridge, linear, logistic, mlp, nearest, rbf,
                                recurrent_net, regression_metrics, split, tensor_net)


def test_metrics_on_small_cases_and_against_counting():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 60).astype(float)
    s = np.round(rng.random(60) * 0.7 + 0.3 * y, 1)  # many ties
    pairs = [(a > b) + 0.5 * (a == b) for a in s[y == 1] for b in s[y == 0]]
    assert auc(y, s) == pytest.approx(np.mean(pairs))
    steps, last = 0.0, 0.0
    for t in np.unique(s)[::-1]:
        recall, precision = np.mean(s[y == 1] >= t), np.mean(y[s >= t])
        steps, last = steps + (recall - last) * precision, recall
    assert average_precision(y, s) == pytest.approx(steps)
    m = classification_metrics([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1])
    assert m["accuracy"] == 0.5 and m["f1"] == 0.5 and m["auc"] == 0.75 and m["brier"] == pytest.approx((0.01 + 0.36 + 0.36 + 0.01) / 4)
    assert calibration_error([1, 0, 1, 0], [0.5] * 4) == 0 and calibration_error([1, 1], [0.05, 0.05]) == pytest.approx(0.95)
    assert false_positives_at([1, 1, 0, 0], [0.9, 0.2, 0.5, 0.1], 0.5) == 0 and false_positives_at([1, 1, 0, 0], [0.9, 0.2, 0.5, 0.1], 1) == 0.5
    r = regression_metrics([1, 2, 3], [1, 2, 5])
    assert r["rmse"] == pytest.approx(math.sqrt(4 / 3)) and r["mae"] == pytest.approx(2 / 3) and r["r2"] == -1
    for bad in (lambda: classification_metrics([0, 2], [0.1, 0.2]), lambda: classification_metrics([0, 1], [0.1, 1.2]), lambda: auc([1], [np.nan]), lambda: auc([1, 0], [1])):
        with pytest.raises(ValidationError):
            bad()


@pytest.mark.parametrize("n", [8, 37, 200])
def test_splits_never_overlap(n):
    y = np.arange(n) % 2
    for seed in range(5):
        for kw in ({}, {"y": y}, {"groups": np.arange(n) // 2}, {"time_order": True}):
            p = split(n, seed, **kw)
            assert sorted(np.concatenate(list(p.values()))) == list(range(n))
            if "groups" in kw:
                assert not {k // 2 for k in p["train"]} & {k // 2 for k in [*p["test"], *p["validation"]]} and not {k // 2 for k in p["test"]} & {k // 2 for k in p["validation"]}
            if "time_order" in kw:
                assert max(p["train"]) < min(p["validation"]) and max(p["validation"]) < min(p["test"])
            if "y" in kw and n > 8:
                assert abs(y[p["test"]].mean() - 0.5) < 0.1
    with pytest.raises(ValidationError):
        split(4, 0)


def test_comparison_uses_the_test_rows_once_and_scales_with_training_rows():
    x, y = dataset("linear", 60)
    x = x * 100 + 50
    calls = []

    def spy(name):
        def fit(a, b, seed):
            calls.append(("fit", name, a.copy()))
            f = logistic()(a, b, seed)

            def predict(z):
                calls.append(("predict", name, z.copy()))
                return f(z)
            return predict
        return fit
    r = compare({"one": [("a", spy("a")), ("b", spy("b"))], "two": [("c", spy("c")), ("d", spy("d"))]}, x, y, seeds=(0,))
    rows = r["runs"][0]["rows"]
    fits = [c for c in calls if c[0] == "fit"]
    assert np.abs(fits[0][2].mean(0)).max() < 1e-9 and np.abs(fits[0][2].std(0) - 1).max() < 1e-9 and len(fits[0][2]) == rows["train"]
    seen = [len(c[2]) for c in calls if c[0] == "predict"]
    part = split(60, 0, y=y)
    test = (x[part["test"]] - x[part["train"]].mean(0)) / x[part["train"]].std(0)
    assert sum(len(c[2]) == len(test) and np.allclose(c[2], test) for c in calls if c[0] == "predict") == 2 and len(seen) == 6  # four on validation, one test per family


def test_repeatable_history_equal_trials_and_verdict():
    x, y = dataset("rings", 80, seed=1)
    good, bad = [("k", kernel_ridge(rbf(0.5)))], [("m", constant)]
    a, b = (compare({"mean": bad, "kernel": good}, x, y, metric="accuracy", seeds=(0, 1, 2, 3)) for _ in range(2))
    assert a["history_sha256"] == b["history_sha256"] and a["verdict"] == "kernel better on this data" and a["gain"] < -0.2
    assert compare({"mean": bad, "kernel": good}, x, y, metric="accuracy", seeds=(0, 1, 2, 4))["history_sha256"] != a["history_sha256"]
    assert compare({"kernel": good, "again": good}, x, y)["verdict"] == "no clear difference"
    assert compare({"kernel": good, "mean": bad}, x, y, seeds=(0,), metric="accuracy")["verdict"] == "no clear difference"  # one seed proves nothing
    with pytest.raises(ValidationError, match="same number"):
        compare({"mean": bad, "kernel": good * 2}, x, y)
    for kw in ({"metric": "x"}, {"task": "x"}, {"seeds": ()}, {"quantum_family": "x"}):
        with pytest.raises(ValidationError):
            compare({"mean": bad, "kernel": good}, x, y, **kw)
    with pytest.raises(ValidationError):
        compare({"mean": bad, "kernel": good}, x, y + 1)


NETS = [(circuit_net(reuploading(2)), "moons"), (hybrid_net(2, reuploading(2, layers=1)), "moons"), (mlp(2), "moons"), (tensor_net(2), "moons"), (circuit_net(convolutional(8)), "bars"), (conv_net(8), "bars"), (circuit_net(graph_network(5)), "graphs"), (graph_net(5), "graphs"),
        (circuit_net(recurrent(6)), "waves"), (recurrent_net(6), "waves")]


@pytest.mark.parametrize("net,data", NETS, ids=[n.name for n, _ in NETS])
def test_derivatives_and_learning_of_every_network(net, data):
    task = "regression" if data == "waves" else "classification"
    x, y = dataset(data, 60)
    p = net.start(1)
    assert net.size == sum(v.size for v in p)
    assert check_gradient(net.loss(x[:2], y[:2], task), *p) < 1e-6
    f = net.fit(task=task, steps=60, rate=0.08)(x, y, 0)
    assert f.losses[-1] < 0.9 * f.losses[0]
    out = f(x)
    assert out.shape == (60,) and (task == "regression" or 0 <= out.min() <= out.max() <= 1)
    assert (net.fit(task=task, steps=3)(x, y, 5)(x) == net.fit(task=task, steps=3)(x, y, 5)(x)).all()


def test_graph_networks_ignore_the_order_of_nodes():
    from sansqrit.study_a28 import _edges
    x, _ = dataset("graphs", 10)
    order = np.array([2, 0, 4, 1, 3])
    pairs, where = _edges(5)
    moved = np.column_stack([x[:, order], np.array([x[:, 5 + where[order[a], order[b]]] for a, b in pairs]).T])
    for net in (graph_net(5), circuit_net(graph_network(5))):
        f = net.predictor(net.start(3), "regression")
        assert f(moved) == pytest.approx(f(x), abs=1e-10)


def test_classical_methods():
    x, y = dataset("linear", 200, noise=0.0)
    r = np.random.default_rng(0)
    w = np.array([0.5, 1.0, -1.0])
    f = linear(1e-12)(x, x @ w + 2, 0)
    assert f(np.eye(3)) == pytest.approx(w + 2, abs=1e-8)
    from scipy.optimize import minimize
    a = np.column_stack([np.ones(200), x])
    noisy = np.where(r.random(200) < 0.1, 1 - y, y)
    best = minimize(lambda v: np.logaddexp(0, a @ v).sum() - noisy @ (a @ v) + 0.5 * 0.01 * 200 * (v[1:] ** 2).sum(), np.zeros(4), tol=1e-12).x
    assert logistic(1e-2)(x, noisy, 0)(x) == pytest.approx(1 / (1 + np.exp(-a @ best)), abs=1e-4)
    assert (nearest(1)(x, y, 0)(x) == y).all()
    assert len({len(v) for v in classical_families(3, trials=3).values()}) == 1 and "linear ridge regression" in classical_families(3, "regression")
    for kind in ("moons", "rings", "linear", "bars", "graphs"):
        a, b = dataset(kind, 40)
        assert len(a) == 40 and set(b) == {0, 1} and (dataset(kind, 40)[0] == a).all()
    with pytest.raises(ValidationError):
        dataset("cats")
