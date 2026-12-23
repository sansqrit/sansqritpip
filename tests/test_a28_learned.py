"""Learned choices are measured on unseen work; what they may never do (exceed limits, change results) is tested separately."""
import itertools
import math

import numpy as np
import pytest

from sansqrit.autodiff_a28 import check_gradient
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.learn_a24 import Model, Turn, convolutional, graph_network, recurrent, reuploading
from sansqrit.learned_a28 import KeepLearner, Network, OrderLearner, ParameterSweep, SimulatorChooser, compile_model, describe, greedy_order, random_network, replay
from sansqrit.quantum import CircuitIR, Parameter


# ------------------------------------------------------------------ simulators
def circuit(kind, n, gates, seed):
    r, c = np.random.default_rng(seed), CircuitIR(n)
    for _ in range(gates):
        a, b = r.choice(n, 2, replace=False).tolist()
        k = r.integers(4)
        if kind == "clifford":
            (c.h(a), c.s(a), c.cx(a, b), c.cz(a, b))[k]
        elif kind == "sparse":
            c.x(a) if k == 0 else c.t(a) if k == 1 else c.cx(a, b) if k == 2 else c.cp(0.3, a, b)
        else:
            c.ry(float(r.normal()), a) if k < 2 else c.rz(0.4, a) if k == 2 else c.cx(a, b)
    if kind == "sparse":
        c.h(0)
    return c


def test_routes_agree_with_dense_results_and_limits_hold():
    from sansqrit.learned_a28 import ROUTES
    for seed in range(6):
        c = circuit("clifford", 5, 30, seed)
        want = [np.abs(np.asarray(c.statevector())) ** 2 @ (1.0 - 2 * (np.arange(32) >> q & 1)) for q in range(5)]
        for f in ROUTES.values():
            assert f(c) == pytest.approx(want, abs=1e-9)
    d = describe(circuit("sparse", 40, 50, 0))
    assert d["log2_support"] == 1 and not d["clifford"]
    s = SimulatorChooser(max_bytes=1 << 20)
    why = s.allowed(d)
    assert "bytes" in why["dense"] and "Clifford" in why["stabilizer"] and why["basis states"] == ""
    with pytest.raises(ResourceLimitExceeded):
        s.choose(circuit("dense", 40, 200, 0))
    with pytest.raises(ValidationError):
        s.choose(circuit("sparse", 40, 50, 0))  # nothing learned yet
    bad = CircuitIR(1, 1); bad.measure(0, 0)
    with pytest.raises(ValidationError):
        describe(bad)


def test_chooser_learns_from_times():
    """With invented times the right answer is known: the test does not depend on the speed of this computer."""
    s = SimulatorChooser(max_bytes=1 << 30)
    r = np.random.default_rng(0)

    def fake(d):
        return {"dense": 1e-6 * d["gates"] * 2 ** d["qubits"] / 100, "basis states": 1e-6 * 2 ** d["log2_work"], "stabilizer": 1e-7 * d["gates"] * d["qubits"] + 1e-5}
    work = [describe(circuit(k, int(r.integers(4, 16)), int(r.integers(10, 80)), i)) for i, k in enumerate(["clifford", "sparse", "dense"] * 20)]
    for d in work:
        for route, why in s.allowed(d).items():
            if not why:
                s.runs.append((route, d, fake(d)[route] * math.exp(0.05 * r.normal())))
    report = s.fit(steps=200)
    assert set(report) == set(s.routes) and all(v["runs"] >= 8 for v in report.values())
    learned = best = rule = 0.0
    for i, k in enumerate(["clifford", "sparse", "dense"] * 10):
        c = circuit(k, int(r.integers(4, 16)), int(r.integers(10, 80)), 1000 + i)
        t = fake(describe(c))
        ok = [x for x, why in s.allowed(describe(c)).items() if not why]
        choice = s.choose(c)
        assert choice["route"] in ok and choice["bytes_at_most"] <= s.max_bytes
        learned += t[choice["route"]]; best += min(t[x] for x in ok); rule += t[s.rule(c)]
    assert learned < 1.5 * best and learned < rule


def test_chooser_on_real_runs():
    s = SimulatorChooser(max_bytes=1 << 26)
    work = [circuit(k, 3 + i % 6, 12 + i, i) for i, k in enumerate(["clifford", "sparse", "dense"] * 9)]
    s.learn(work, repeats=1, steps=60)
    e = s.evaluate([circuit(k, 4 + i % 5, 20, 100 + i) for i, k in enumerate(["clifford", "sparse", "dense"])], repeats=1)
    assert e["seconds"]["best"] <= e["seconds"]["learned"] and len(e["rows"]) == 3 and e["median_error_factor"] >= 1
    c = circuit("sparse", 30, 20, 1)
    out, r = s.run(c)
    assert r["route"] == "basis states" and len(out) == 30


# ------------------------------------------------------------------ contraction
def test_costs_and_best_order_against_enumeration():
    for seed in range(5):
        net = random_network(5, seed=seed, open=1)

        def every(live, new):
            if len(live) == 1:
                yield []
            for a, b in itertools.combinations(live, 2):
                for rest in every([k for k in live if k not in (a, b)] + [new], new + 1):
                    yield [(a, b), *rest]
        cheapest = min(net.cost(o)["multiplications"] for o in every(list(range(5)), 5))
        order, cost = net.best()
        assert cost == cheapest == net.cost(order)["multiplications"]
        r = np.random.default_rng(seed)
        arrays = [r.normal(size=[net.size[i] for i in sorted(t)]) for t in net.tensors]
        whole = np.einsum(",".join("".join(sorted(t)) for t in net.tensors) + "->" + "".join(sorted(net.open)), *arrays)
        for o in (order, greedy_order(net)):
            assert net.contract(arrays, o) == pytest.approx(whole)
        path, _ = np.einsum_path(",".join("".join(sorted(t)) for t in net.tensors) + "->" + "".join(sorted(net.open)), *arrays, optimize="optimal")
        assert cost <= _numpy_cost(net, path[1:]) + 1e-9  # NumPy's own search is not better
    for bad in ([(0, 0)], [(0, 9)], [(0, 1)]):
        with pytest.raises(ValidationError):
            net.cost(bad)
    with pytest.raises(ValidationError):
        Network(["ab", "a", "a"], {"a": 2, "b": 2})
    with pytest.raises(ResourceLimitExceeded):
        random_network(13).best()


def _numpy_cost(net, path):
    names, order, new = list(range(len(net.tensors))), [], len(net.tensors)
    for step in path:
        picked = [names[k] for k in step]
        names = [n for k, n in enumerate(names) if k not in step]
        while len(picked) > 1:
            order.append((picked[0], picked[1])); picked = [new, *picked[2:]]; new += 1
        names.append(picked[0])
    return net.cost(order)["multiplications"]


def test_order_learner_on_larger_networks():
    train = [random_network(int(6 + k % 3), seed=k) for k in range(24)]
    learner = OrderLearner(hidden=6)
    small = OrderLearner(hidden=2)
    assert check_gradient(small.loss(train[:2]), *small.net.start(0)) < 1e-6
    losses = learner.learn(train, steps=120)
    assert losses[-1] < 0.7 * losses[0]
    ratio = {"learned": [], "greedy": [], "alone": []}
    for k in range(25):
        net = random_network(10, seed=500 + k)
        _, best = net.best()
        for name, o in (("learned", learner.order(net)), ("greedy", greedy_order(net)), ("alone", learner.raw_order(net))):
            ratio[name].append(net.cost(o)["multiplications"] / best)
    mean = {k: np.exp(np.mean(np.log(v))) for k, v in ratio.items()}
    assert all(a <= b + 1e-12 for a, b in zip(ratio["learned"], ratio["greedy"])) and min(ratio["learned"]) >= 1 - 1e-12 and mean["learned"] <= mean["greedy"]
    with pytest.raises(ValidationError):
        OrderLearner().order(net)


# ------------------------------------------------------------------ cache
def trace(n, seed):
    """A few names come back often; a scan of names that never return passes through."""
    r = np.random.default_rng(seed)
    out = []
    for k in range(n):
        if r.random() < 0.5:
            j = int(r.zipf(1.6)) % 30
            out.append((f"hot {j}", 100, 0.01 * (1 + j % 5)))
        else:
            out.append((f"once {seed} {k}", 100, 0.02))
    return out


def test_replay_against_a_simple_cache():
    from collections import OrderedDict
    t = trace(800, 0)
    kept, hits = OrderedDict(), 0
    for name, _, _ in t:
        if name in kept:
            hits += 1; kept.move_to_end(name)
        else:
            kept[name] = 1
            if len(kept) > 10:
                kept.popitem(last=False)
    assert replay(t, 1000)["hit_rate"] == hits / 800
    # Belady's rule: no other choice of what to drop is better (all choices tried)
    from functools import lru_cache
    small = [("abcdeabdceab"[k], 1, 1.0) for k in range(12)]

    @lru_cache(None)
    def most(k, inside):
        if k == 12:
            return 0
        n = small[k][0]
        if n in inside:
            return 1 + most(k + 1, inside)
        options = [inside] + [inside | {n}] * (len(inside) < 3) + [inside - {o} | {n} for o in inside]
        return max(most(k + 1, frozenset(o)) for o in options)
    assert replay(small, 3, "best")["seconds_saved"] == most(0, frozenset())
    assert replay([("a", 50, 1.0), ("a", 50, 1.0)], 10)["hit_rate"] == 0
    with pytest.raises(ValidationError):
        replay([], 10)


def test_keep_learner_on_a_new_trace():
    k = KeepLearner(horizon=100, hidden=3)
    old = trace(1500, 1)
    x, y = k.examples(old)
    assert check_gradient(k.net.loss(x[:20], y[:20], "classification"), *k.net.start(0)) < 1e-6
    assert k.learn(old, steps=150)[-1] < 0.5
    new = trace(1500, 2)
    r = {p if isinstance(p, str) else "learned": replay(new, 1500, p)["share_saved"] for p in ("lru", "dual", "best", k.value)}
    assert r["lru"] < r["learned"] <= r["best"] + 0.02
    # a loop longer than the cache: LRU finds almost nothing, and the horizon is chosen from past requests only
    loop = [(f"loop {k % 14}", 100, 0.02) if k % 3 else (f"hot {k // 3 % 4}", 100, 0.05) for k in range(1200)]
    t = KeepLearner.tuned(loop, 1000, steps=100)
    assert t.horizon in (12, 14, 28) and replay(loop, 1000, t.value)["share_saved"] > replay(loop, 1000, "lru")["share_saved"]
    with pytest.raises(ValidationError):
        KeepLearner.tuned([(str(i), 1, 1.0) for i in range(300)], 10)
    # examples never look past the end of what was recorded
    assert len(x) == 1400
    with pytest.raises(ValidationError):
        KeepLearner().value(x[0])
    with pytest.raises(ValidationError):
        KeepLearner(horizon=10).examples([(str(i), 1, 1.0) for i in range(100)])


# ------------------------------------------------------------------ compiled models
def random_model(seed):
    r, turns = np.random.default_rng(seed), []
    for _ in range(25):
        g = str(r.choice(["Rx", "Ry", "Rz", "Rz", "RZZ", "RXX", "CZ", "CZ", "CNOT", "CNOT", "CRz", "CRx"]))
        q = tuple(int(v) for v in r.choice(3, 1 if g in ("Rx", "Ry", "Rz") else 2, replace=False))
        if g in ("CZ", "CNOT"):
            turns.append(Turn(g, q))
        else:
            f = int(r.integers(2)) if r.random() < 0.4 else None
            turns.append(Turn(g, q, int(r.integers(6)) if r.random() < 0.7 else None, int(r.integers(6)) if f is not None and r.random() < 0.7 else None, f, float(r.normal()) if r.random() < 0.3 else 0.0))
    return Model("random", 3, 6, 2, tuple(turns), (0,) if seed % 2 else (0, 2))


@pytest.mark.parametrize("model", [*(random_model(s) for s in range(40)), reuploading(2), convolutional(4), recurrent(3), graph_network(3)], ids=lambda m: m.name)
def test_compiled_models_give_the_same_output_and_derivative(model):
    r = np.random.default_rng(1)
    x, w = r.normal(size=(4, model.n_features)), r.normal(size=model.n_weights)
    c = compile_model(model)
    assert c.predict(x, w) == pytest.approx(model.predict(x, w), abs=1e-12)
    d = r.normal(size=(4, 1)) * model._z
    assert c.gradient(x, w, d) == pytest.approx(model.gradient(x, w, d), abs=1e-11)
    a = c.report()
    assert a["after"]["gates"] <= a["before"]["gates"] and a["compile_seconds"] > 0


def test_compiling_removes_what_nobody_sees():
    m = Model("m", 3, 6, 0, (Turn("Rz", (0,), 0), Turn("CNOT", (1, 0)), Turn("Ry", (0,), 1), Turn("CZ", (0, 1)), Turn("Rz", (0,), 2), Turn("CZ", (1, 0)), Turn("Ry", (2,), 3), Turn("Rz", (0,), 4), Turn("Ry", (0,), 5)), (0,))
    c = compile_model(m)
    assert [t.gate for t in c.model.turns] == ["Ry", "Rz", "Ry"] and c.model.n_weights == 3 and c.matrix.sum() == 4  # weights 2 and 4 now act together
    assert c.report()["before"]["shifted_circuits"] == 12 and c.report()["after"]["shifted_circuits"] == 6
    assert len(compile_model(Model("last", 1, 1, 0, (Turn("Ry", (0,), 0), Turn("Rz", (0,), 0)), (0,))).model.turns) == 1


# ------------------------------------------------------------------ sweeps
def swept():
    a, b = Parameter("a"), Parameter("b")
    c = CircuitIR(3)
    c.h(0).ry(a, 0).rz(2 * a + b / 3, 1).cx(0, 1).rx(a * b, 1).s(1).swap(1, 2).crx(b, 0, 2).t(0).sx(2).p(b, 2).cz(0, 2).ry(a, 2).rzz(b, 1, 2)
    return c, a, b


def test_sweep_against_fresh_circuits_and_differences():
    c, a, b = swept()
    s = ParameterSweep(c, (0, 2))
    v = np.vstack([np.random.default_rng(0).normal(size=(6, 2)), [[0, 0], [math.pi, 0], [1e-300, -0.0]]])  # also where terms vanish
    z = np.array([((1 - 2 * (k & 1)) + (1 - 2 * (k >> 2 & 1))) / 2 for k in range(8)])
    fresh = lambda p: float(np.abs(np.asarray(c.bind(dict(zip((a, b), map(float, p)))).statevector())) ** 2 @ z)
    assert [p.name for p in s.parameters] == ["a", "b"] and s.values(v) == pytest.approx([fresh(p) for p in v], abs=1e-12)
    out, g = s.gradients(v)
    assert out == pytest.approx(s.values(v), abs=1e-14)
    h = 1e-6
    want = [[(fresh(p + h * e) - fresh(p - h * e)) / (2 * h) for e in np.eye(2)] for p in v]
    assert g == pytest.approx(np.array(want), abs=1e-8)
    e = s.evaluations()
    assert e["shifted circuits"] == 2 * 6 + 4 and e["central differences"] == 4
    assert ParameterSweep(swept()[0], (0, 2)).reused and not ParameterSweep(swept()[0], (1,)).reused
    with pytest.raises(ValidationError):
        s.values([[1, 2, 3]])
    with pytest.raises(ResourceLimitExceeded):
        ParameterSweep(c, (0,), max_values=10).values(v)
    m = CircuitIR(1, 1); m.measure(0, 0)
    for bad in (m, CircuitIR(3).ccx(0, 1, 2)):
        with pytest.raises(ValidationError):
            ParameterSweep(bad, (0,))


def test_random_circuits_get_nothing_from_kept_plans():
    """Negative control: structures that never repeat cannot be reused, and the results stay right."""
    ParameterSweep._plans.clear()
    r, reused = np.random.default_rng(0), 0
    for k in range(20):
        t, c = Parameter("t"), CircuitIR(3)
        for _ in range(12):
            q = r.choice(3, 2, replace=False).tolist()
            c.ry(t, q[0]) if r.random() < 0.3 else c.rx(float(r.normal()), q[0]) if r.random() < 0.5 else c.cx(*q)
        c.ry(t, 0)
        s = ParameterSweep(c, (0,))
        reused += s.reused
        assert s.values([[0.7]])[0] == pytest.approx(np.abs(np.asarray(c.bind({t: 0.7}).statevector())) ** 2 @ (1.0 - 2 * (np.arange(8) & 1)), abs=1e-12)
    assert reused == 0 and len(ParameterSweep._plans) == 20
