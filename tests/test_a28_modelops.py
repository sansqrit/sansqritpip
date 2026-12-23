"""Leaks, changed files, late models, releases without permission and private values must all be stopped."""
import json
import math
import threading
import time

import numpy as np
import pytest

from sansqrit.errors import SecurityError, ValidationError
from sansqrit.kernels_a28 import FidelityKernel, feature_map
from sansqrit.learn_a24 import reuploading
from sansqrit.modelops_a28 import DriftMonitor, ExperimentLog, MLTask, ModelRegistry, PilotGate, Predictor, PrivacyGate, Reducer, choose_model, data_quality, group_report, private_fit, reduction_study, resource_audit, serve_stream
from sansqrit.study_a28 import circuit_net, classical_families, compare, constant, dataset, kernel_ridge, logistic, mlp, rbf

X, Y = dataset("moons", 60)
ROWS = [{"a": a, "b": b, "sold": y, "customer": k // 3, "day": k // 2, "refund": y * 3.0} for k, ((a, b), y) in enumerate(zip(X.tolist(), Y.tolist()))]


# ------------------------------------------------------------------ data
def test_task_refuses_leaks_and_wrong_rows():
    t = MLTask("classification", ("a", "b"), "sold", forbidden=("refund",))
    x, y = t.arrays(ROWS)
    assert (x == X).all() and (y == Y).all()
    for features in (("a", "sold"), ("a", "refund")):
        with pytest.raises(ValidationError, match="must not be a feature"):
            MLTask("classification", features, "sold", forbidden=("refund",))
    with pytest.raises(ValidationError, match="'refund' determines"):  # not declared, but found
        MLTask("classification", ("a", "refund"), "sold").arrays(ROWS)
    with pytest.raises(ValidationError, match="determines"):
        MLTask("regression", ("a", "c"), "b").arrays([{**r, "c": 5 - 2 * r["b"]} for r in ROWS])
    for change, match in (({"a": None}, "finite"), ({"a": "3"}, "finite"), ({"a": math.nan}, "finite"), ({"sold": 2}, "labels")):
        with pytest.raises(ValidationError, match=match):
            t.arrays([{**ROWS[0], **change}, *ROWS[1:]])
    with pytest.raises(ValidationError, match="no column"):
        t.arrays([{"a": 1}, *ROWS[1:]])
    with pytest.raises(ValidationError):
        MLTask("ranking", ("a",), "b")


def test_task_splits():
    every = lambda p: sorted(np.concatenate(list(p.values())))
    p = MLTask("classification", ("a", "b"), "sold", group="customer").split(ROWS)
    who = {k: {ROWS[i]["customer"] for i in v} for k, v in p.items()}
    assert every(p) == list(range(60)) and not who["train"] & who["test"] and not who["train"] & who["validation"] and not who["validation"] & who["test"]
    shuffled = [ROWS[k] for k in np.random.default_rng(0).permutation(60)]
    p = MLTask("classification", ("a", "b"), "sold", time="day").split(shuffled)
    day = {k: [shuffled[i]["day"] for i in v] for k, v in p.items()}
    assert every(p) == list(range(60)) and max(day["train"]) < min(day["validation"]) and max(day["validation"]) < min(day["test"])
    with pytest.raises(ValidationError):
        MLTask("classification", ("a", "b"), "sold", time="day").split([{**r, "day": 1} for r in ROWS])


def test_quality():
    rows = [{"v": float(k % 7), "e": 0.5, "c": 1.0, "t": k % 2} for k in range(100)]
    rows[3]["v"], rows[4]["v"], rows[5]["v"] = None, math.nan, 1e6
    r = data_quality(rows, ["v", "c"], uncertainty={"v": "e"}, target="t", min_coverage=0.9)
    assert r["columns"]["v"]["coverage"] == 0.98 and r["columns"]["v"]["outliers"] == 1 and r["columns"]["c"]["constant"] and r["labels"] == {"0": 50, "1": 50} and r["complete_rows"] == 0.98
    assert r["repeated_rows"] > 50 and r["contradicting_rows"] == 7
    clean = [{"v": x + n, "e": 1.0} for x, n in np.random.default_rng(0).normal(size=(4000, 2)) * [2, 1]]
    assert data_quality(clean, ["v"], uncertainty={"v": "e"})["columns"]["v"]["reliability"] == pytest.approx(0.8, abs=0.03)  # 4 / (4 + 1)
    with pytest.raises(ValidationError, match="coverage below 0.99"):
        data_quality(rows, ["v", "c"], min_coverage=0.99)


def test_reduction():
    r = np.random.default_rng(0)
    core = r.normal(size=(80, 2))
    x = core @ r.normal(size=(2, 6)) + 0.01 * r.normal(size=(80, 6))
    y = (core[:, 0] > 0).astype(float)
    p = Reducer(2).fit(x[:50], y[:50])
    assert p.kept > 0.999 and p(x).shape == (80, 2)
    z = np.column_stack([r.normal(size=80), y + 0.1 * r.normal(size=80), r.normal(size=80)])
    assert Reducer(1, "selection").fit(z, y).kept == [1]
    s = reduction_study(lambda n: [(f"width {w}", kernel_ridge(rbf(w))) for w in (1.0, 2.0)], x, y, [6, 2, 1])
    assert [q["qubits_saved"] for q in s] == [0, 4, 5] and s[1]["change"] > -0.03 and s[2]["value"] < s[1]["value"] and {q["trials"] for q in s} == {2} and s[0]["test_rows"] == s[1]["test_rows"] == s[2]["test_rows"]
    with pytest.raises(ValidationError):
        Reducer(9).fit(x, y)


def test_resource_audit_against_counting():
    from sansqrit.autodiff_a28 import shift_rule
    m = reuploading(2, qubits=2, layers=1)
    a = resource_audit(m, train_rows=5, predict_rows=7, steps=3, shots=100)
    _, circuits = shift_rule(m, X[:5], np.zeros(m.n_weights))
    assert a["circuits"] == {"training": 3 * (circuits + 5), "prediction": 7} and a["shots"] == 100 * (3 * (circuits + 5) + 7) and a["measured_qubits"] == 2 * a["shots"]
    c = m.circuit(X[0], np.zeros(m.n_weights))
    assert a["gates_per_circuit"] == {"all": len(c.instructions), "two_qubit": sum(len(i.qubits) == 2 for i in c.instructions)} and a["feature_uploads_per_circuit"] == 4
    k = resource_audit(m, train_rows=5, predict_rows=7, steps=0, shots=100, method="kernel", raw_features=9)
    assert k["circuits"] == {"training": 10, "prediction": 35} and k["gates_per_circuit"]["all"] == 2 * len(c.instructions) and k["classical_operations"]["reduction"] == 2 * 12 * 9 * 2
    with pytest.raises(ValidationError):
        resource_audit(m, train_rows=-1, predict_rows=1, steps=1, shots=1)


# ------------------------------------------------------------------ portable models
MODELS = {k: Predictor.train(feature_map(2, qubits=2) if k == "kernel" else reuploading(2, layers=1), X, Y, kind=k, steps=30) for k in ("circuit", "kernel", "linear")}


@pytest.mark.parametrize("kind", MODELS)
def test_models_survive_saving(kind):
    p = MODELS[kind]
    text = p.to_json(notes="x")
    q = Predictor.from_json(text)
    assert (q.predict(X) == p.predict(X)).all() and q.to_json(notes="x") == text and np.mean((p(X) >= 0.5) == Y) > 0.75
    d = json.loads(text)
    d["data"]["weights"][0] += 1e-9
    with pytest.raises(SecurityError):
        Predictor.from_json(json.dumps(d))


def signed(change):
    from sansqrit.modelops_a28 import _sha
    d = json.loads(MODELS["circuit"].to_json())
    d.pop("sha256")
    change(d)
    return json.dumps({**d, "sha256": _sha(d)})


@pytest.mark.parametrize("change,match", [
    (lambda d: d.update(format=2), "format 2"), (lambda d: d["needs"].update({"not-a-package": "1.0"}), "pip install not-a-package==1.0"), (lambda d: d["probe"]["outputs"].__setitem__(0, 0.123), "changed its behaviour"), (lambda d: d.pop("mean"), "incomplete"),
    (lambda d: d.update(kind="pickle"), "unknown kind"), (lambda d: d["spread"].__setitem__(0, 0), "not usable"), (lambda d: d["data"]["model"]["turns"].append(["EVIL", [0], None, None, None, 0.0]), "unsupported gate")])
def test_wrong_manifests_are_refused_with_a_reason(change, match):
    with pytest.raises(ValidationError, match=match):
        Predictor.from_json(signed(change))


def test_not_a_model():
    for text in ("", "[]", "{}", "[" * 100000):
        with pytest.raises(ValidationError):
            Predictor.from_json(text)


# ------------------------------------------------------------------ experiments
def study(*, seed, shots):
    k = FidelityKernel(feature_map(2, qubits=2), shots=shots, seed=seed)(X[:10])
    return {"mean": k.mean(), "largest": k.max()}


def test_experiments_repeat(tmp_path):
    log = ExperimentLog(tmp_path / "log.jsonl")
    e = log.run("kernel", study, {"shots": 50}, seed=1, data=[X])
    r = log.repeat(e["id"], study, data=[X], seeds=range(2, 12))
    assert r["reproduced"] and r["new_seeds"]["mean"]["consistent"] and r["new_seeds"]["mean"]["deviation"] > 0
    assert not log.repeat(1, lambda **k: {n: v + 1e-3 for n, v in study(**k).items()}, data=[X])["reproduced"]
    other = log.repeat(1, lambda **k: {n: v + 1 for n, v in study(**k).items()}, data=[X], seeds=range(2, 12))
    assert not other["new_seeds"]["mean"]["consistent"]
    with pytest.raises(ValidationError, match="not the data"):
        log.repeat(1, study, data=[X + 1e-12])
    with pytest.raises(ValidationError, match="recorded"):
        log.run("bad", lambda **k: 1 / 0, {}, seed=0)
    assert [e["error"] is None for e in log.entries()] == [True, False] and log.entries()[1]["error"].startswith("ZeroDivisionError")
    with open(log.path, "a") as f:
        f.write('{"cut off')  # a crash while writing
    assert len(log.entries()) == 2
    log.path.write_text("damaged\n" + log.path.read_text())
    with pytest.raises(ValidationError, match="line 1"):
        log.entries()


# ------------------------------------------------------------------ groups, choice, gate
def test_groups():
    y = np.array([1, 0] * 50 + [1, 0] * 50 + [1, 0])
    g = ["x"] * 100 + ["y"] * 100 + ["z"] * 2
    p = np.where(y == 1, 0.9, 0.1).astype(float)
    p[100:140] = 0.1  # group y: 20 of 50 positives are missed
    r = group_report(y, p, g)
    assert r["groups"]["y"]["recall"] == 0.6 and r["gaps"]["recall"] == pytest.approx(0.4) and r["gaps"]["false_positive_rate"] == 0 and r["groups"]["z"]["rows"] == 2 and "only 2 rows" in r["notes"][0]
    assert r["gaps"]["selection"] == pytest.approx(0.2)
    group_report(y, p, g, limits={"recall": 0.5})
    for limits in ({"recall": 0.3}, {"unknown": 1}):
        with pytest.raises(ValidationError):
            group_report(y, p, g, limits=limits)
    with pytest.raises(ValidationError, match="could not be measured"):
        group_report(y[:100], p[:100], g[:100], limits={"recall": 0.5})


@pytest.fixture(scope="module")
def evidence():
    fams = {"quantum kernel": [(f"r{r}", kernel_ridge(FidelityKernel(feature_map(2, qubits=2)), r)) for r in (1e-2, 1e-1, 1)], **classical_families(2, trials=3, steps=40)}
    return lambda: compare(fams, *dataset("moons", 60, noise=0.2), seeds=(0, 1, 2, 3, 4))


def test_choice_needs_evidence(evidence):
    e = evidence()
    r = choose_model([e], metric="auc", wanted=["quantum transformer"], qubits={"quantum kernel": 2})
    assert r["chosen"] in e["table"] and r["refused"]["quantum transformer"] == "no comparison was run for it" and set(r["refused"]) | {r["chosen"]} == {*e["table"], "quantum transformer"}
    assert "2 qubits" in choose_model([e], metric="auc", qubits={"quantum kernel": 2}, max_qubits=1)["refused"]["quantum kernel"]
    assert choose_model([e], metric="auc", minimum=1.1)["chosen"] is None
    changed = json.loads(json.dumps(e))
    changed["runs"][0]["test"]["auc"] = 1.0
    with pytest.raises(SecurityError):
        choose_model([changed], metric="auc")
    other = compare({"a": [("m", constant)], "b": [("l", logistic())]}, *dataset("moons", 60, noise=0.2), seeds=(7, 8))
    with pytest.raises(ValidationError, match="different test rows"):
        choose_model([e, other], metric="auc")


def test_gate(evidence, tmp_path):
    e, again = evidence(), evidence()
    gate = PilotGate(tmp_path / "gate.json")
    base = dict(family="quantum kernel", metric="auc", seeds=[0, 1, 2, 3, 4], families=list(e["table"]), trials=3, by="Kim")
    gate.write(minimum=0.5, min_gain=0.05, **base)
    r = gate.judge(e, again)
    assert not r["passed"] and any("gain" in f for f in r["failed"]) and r["checks"]["repeated with the same history"] and r["checks"]["auc reaches 0.5"]
    assert "repeated with the same history" in gate.judge(e, {})["failed"]
    with pytest.raises(ValidationError, match="already written"):
        gate.write(minimum=0, min_gain=-1, **base)
    d = json.loads(gate.path.read_text()); d["min_gain"] = -1
    gate.path.write_text(json.dumps(d))
    with pytest.raises(SecurityError):
        gate.judge(e, again)
    easy = PilotGate(tmp_path / "easy.json")
    easy.write(family="kernel", metric="accuracy", minimum=0.7, min_gain=0.1, seeds=range(6), families=["kernel", "mean", "mean 2"], trials=3, by="Kim")
    fams = {"kernel": [("k", kernel_ridge(rbf()))] * 3, "mean": [("m", constant)] * 3, "mean 2": [("m", constant)] * 3}
    good = compare(fams, *dataset("rings", 80), metric="accuracy", seeds=range(6))
    assert easy.judge(good, good)["passed"]
    with pytest.raises(ValidationError):
        PilotGate(tmp_path / "x.json").write(minimum=0, min_gain=0, **{**base, "seeds": [1, 2]})


# ------------------------------------------------------------------ releases
def test_releases(tmp_path):
    r = ModelRegistry(tmp_path)
    for k, m in (("1", "linear"), ("2", "circuit"), ("3", "kernel")):
        r.add(k, MODELS[m], evidence={"auc": 0.9}, by="Ana")
    with pytest.raises(ValidationError, match="no version is active"):
        r.serve(X)
    r.shadow("1", by="Bo", reason="first"); r.promote("1", by="Bo", reason="first")
    r.shadow("2", by="Bo", reason="try")
    written = []
    s = r.serve(X, written.append)
    assert s["version"] == "1" and (written[0] == MODELS["linear"](X)).all() and len(written) == 1 and s["shadow"]["version"] == "2" and s["shadow"]["largest_difference"] > 0
    with pytest.raises(SecurityError):
        r.promote("2", by="Ana", reason="my own")
    with pytest.raises(ValidationError, match="shadow"):
        r.promote("3", by="Bo", reason="skip the shadow")
    with pytest.raises(ValidationError):
        r.promote("2", by="Bo", reason=" ")
    assert r.status()["active"] == "1"
    r.promote("2", by="Bo", reason="better"); r.shadow("3", by="Bo", reason="try"); r.promote("3", by="Bo", reason="better")
    assert r.rollback(by="Bo", reason="bad")["active"] == "2" and r.rollback(by="Bo", reason="worse")["active"] == "1"
    assert (r.serve(X)["values"] == MODELS["linear"](X)).all()
    with pytest.raises(ValidationError, match="no earlier"):
        r.rollback(by="Bo", reason="more")
    again = ModelRegistry(tmp_path)
    assert again.status()["active"] == "1" and [h["what"] for h in again.status()["history"]].count("rollback") == 2
    with pytest.raises(ValidationError, match="never replaced"):
        again.add("1", MODELS["kernel"], evidence={"a": 1}, by="Ana")
    again.shadow("2", by="Bo", reason="x")
    f = tmp_path / "2.model.json"
    f.write_text(f.read_text().replace("circuit", "Circuit"))
    s = again.serve(X)  # a damaged shadow does not touch the answer
    assert (s["values"] == MODELS["linear"](X)).all() and "SecurityError" in s["shadow"]["error"]
    with pytest.raises(SecurityError):
        again.promote("2", by="Bo", reason="x")
    for bad in ("../x", "", ".x"):
        with pytest.raises(ValidationError):
            r.add(bad, MODELS["linear"], evidence={"a": 1}, by="Ana")


# ------------------------------------------------------------------ serving
def test_stream_keeps_the_deadline_and_says_what_it_used():
    def run():
        gate = threading.Event()

        def main(b):
            if b == "slow":
                gate.wait(5)
            if b == "bad":
                raise RuntimeError("x")
            return f"main {b}"
        out = []
        for r in serve_stream(["a", "slow", "b", "c", "bad", "d"], main, lambda b: f"fallback {b}", deadline=0.3):
            out.append(r)
            if r["batch"] == 2:
                gate.set(); time.sleep(0.2)
        assert all(r["in_time"] == (r["seconds"] <= 0.35) for r in out)  # a late answer is never called punctual
        return out
    for _ in range(3):  # on a busy computer a thread can wake up too late, so the punctual run may need another try
        out = run()
        if all(r["in_time"] for r in out) and out[2]["seconds"] < 0.2:
            break
    assert [r["method"] for r in out] == ["main", "fallback", "fallback", "main", "fallback", "main"] and [r["values"] for r in out] == ["main a", "fallback slow", "fallback b", "main c", "fallback bad", "main d"]
    assert out[1]["reason"] == "the main model was late" and "busy" in out[2]["reason"] and "RuntimeError" in out[4]["reason"] and all(r["in_time"] for r in out) and out[2]["seconds"] < 0.2
    batches = np.array_split(X, 6)
    v = [r["values"] for r in serve_stream(batches, MODELS["circuit"], MODELS["linear"], deadline=5)]
    assert np.concatenate(v) == pytest.approx(MODELS["circuit"](X), abs=1e-12)
    with pytest.raises(ValidationError):
        next(serve_stream([1], str, str, deadline=0))


def test_drift_alarm_rate_and_power():
    rng, m = np.random.default_rng(0), MODELS["circuit"]
    x, y = dataset("moons", 300, seed=1)
    d = DriftMonitor(x, m(x), errors=np.abs(m(x) - y), names=["a", "b"], false_alarms=0.05)
    window = lambda k, shift: (lambda a, b: d.check(a + [shift, 0], m(a + [shift, 0]), errors=np.abs(m(a + [shift, 0]) - b)))(*dataset("moons", 60, seed=k))
    quiet = sum(window(k, 0.0)["alarm"] for k in range(100, 200))
    assert quiet <= 12  # expected at most 5; more than 12 has a chance below 0.3 percent
    moved = [window(k, 0.8) for k in range(200, 220)]
    assert all(w["alarm"] and "a" in w["changed"] and "b" not in w["changed"] for w in moved)
    # the relation changes while the rows look the same: only the labels show it
    a, b = dataset("moons", 60, seed=300)
    w = d.check(a, m(a), errors=np.abs(m(a) - (1 - b)))
    assert w["changed"] == ["error"] and w["advice"] == "retrain or go back"
    with pytest.raises(ValidationError):
        d.check(a[:5], m(a[:5]))


# ------------------------------------------------------------------ privacy
def test_sensitive_values_stay():
    m = reuploading(2, qubits=2, layers=1)
    w = np.full(m.n_weights, 0.5)
    rows = [{"age": 47.25, "size": 1.5, "colour": 0.75}]
    g = PrivacyGate(["age"], {"cloud": [], "partner": ["age"]})
    for provider, features in (("cloud", ["age", "size"]), ("unknown", ["size", "colour"])):
        with pytest.raises(SecurityError):
            g.circuits(m, w, rows, features, provider=provider)
    [c] = g.circuits(m, w, rows, ["size", "colour"], provider="cloud")
    angles = [p for i in c.instructions for p in i.params]
    assert not any(math.isclose((a - 0.5) / 0.5, 47.25) for a in angles) and any(math.isclose((a - 0.5) / 0.5, 1.5) for a in angles)
    [c] = g.circuits(m, w, rows, ["age", "size"], provider="local")
    assert any(math.isclose((p - 0.5) / 0.5, 47.25) for i in c.instructions for p in i.params)  # angles do reveal the value: that is why they are held back
    assert len(g.circuits(m, w, rows, ["age", "size"], provider="partner")) == 1
    assert "47.25" not in json.dumps(g.log) and [e["allowed"] for e in g.log] == [False, False, True, True, True]
    with pytest.raises(ValidationError):
        PrivacyGate(["age"], {"cloud": ["size"]})


def test_private_training():
    x, y = dataset("linear", 60)
    net = mlp(3, 3)
    r = private_fit(net, x, y, noise=4.0, steps=20, rate=2.0, seed=0)
    rho = 20 / 32
    assert r["epsilon"] == pytest.approx(rho + 2 * math.sqrt(rho * math.log(1e5))) and r["seeded"]
    loud = private_fit(net, x, y, noise=400.0, steps=20, rate=2.0, seed=0)
    acc = lambda f: np.mean((f["predict"](x) >= 0.5) == y)
    assert acc(r) > 0.75 and loud["epsilon"] < 0.1
    # one row, however extreme, moves the sum of a step by at most the clip
    from sansqrit.autodiff_a28 import gradient
    _, g = gradient(net.loss(x[:1] * 1e3, y[:1], "classification"), *net.start(0))
    assert math.sqrt(sum((v ** 2).sum() for v in g)) > 0
    a = private_fit(net, x, y, noise=1e-9, clip=0.01, steps=1, rate=60.0, seed=0)["parameters"]
    b = private_fit(net, np.vstack([x[:-1], x[-1:] * 1e6]), y, noise=1e-9, clip=0.01, steps=1, rate=60.0, seed=0)["parameters"]
    assert math.sqrt(sum(((p - q) ** 2).sum() for p, q in zip(a, b))) <= 2 * 0.01 + 1e-6
    q = private_fit(circuit_net(reuploading(3, layers=1)), x[:20], y[:20], noise=2.0, steps=3)
    assert not q["seeded"] and q["predict"](x).shape == (60,)
