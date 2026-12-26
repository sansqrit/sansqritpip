"""Alpha 37: quality numbers of trained circuits, circuits built for a task, attention, and derivatives through tensor trains."""
import copy
import json
import math

import numpy as np
import pytest

from sansqrit.attention_a37 import attention_net, attention_study, classical_attention_net, lookup_sequences, row_overlaps, with_shots
from sansqrit.autodiff_a28 import check_gradient
from sansqrit.design_a37 import cancel_pairs, gate_pool, grow, growth_study, net_predict, prune, prune_study, rebuild, search_circuits, search_study
from sansqrit.errors import ExecutionModeError, FeatureNotAvailableError, ResourceLimitExceeded, SansqritError, ValidationError, VerificationError
from sansqrit.learn_a24 import Model, Turn, reuploading
from sansqrit.quality_a37 import describe, diagnose, entangling, expressibility, haar_divergence, meyer_wallach, quality_study
from sansqrit.quantum.advanced import adjoint_gradient
from sansqrit.quantum.circuit_ir import CircuitIR, ghz_circuit
from sansqrit.quantum.observables import PauliSum
from sansqrit.quantum.parameters import Parameter
from sansqrit.study_a28 import dataset
from sansqrit.traingrad_a37 import _layers, gradient_study, ising_energy, ising_model, minimise_energy, train_gradient


def signs(kind, rows, seed):
    x, y = dataset(kind, rows, seed=seed)
    return x, 2.0 * y - 1


# ---------------------------------------------------------------- expressibility and entanglement
def test_expressibility_against_cases_with_a_known_answer():
    nothing = Model("nothing", 2, 1, 1, (Turn("Rz", (0,), 0),), (0,))
    r = expressibility(nothing, pairs=500, bins=75)
    assert r["divergence"] == pytest.approx(3 * math.log(75), rel=1e-9) == pytest.approx(r["no_circuit"], rel=1e-9)  # every overlap is 1
    # One turn: overlap cos^2(d/2) with d uniform, so its density is the arcsine law. The divergence from a flat law follows by integration.
    turn = Model("turn", 1, 1, 1, (Turn("Ry", (0,), 0),), (0,))
    edge = 2 / math.pi * np.arcsin(np.sqrt(np.arange(76) / 75))
    p = np.diff(edge)
    exact = float((p * np.log(p * 75)).sum())
    r = expressibility(turn, pairs=15_000, bins=75, seed=1)
    assert abs(r["divergence"] - exact) < 5 * r["spread"] + 2 * r["floor"]
    # Euler angles with the right law for the middle angle are random states of a qubit; many layers come close.
    deep = expressibility(reuploading(1, qubits=2, layers=5), pairs=4000, seed=2)
    assert deep["divergence"] < 0.05 < exact and deep["mean_square_overlap"] == pytest.approx(0.1, abs=0.02) and deep["random_mean_square_overlap"] == 0.1


def test_random_states_reach_the_floor_and_shots_are_counted():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(2, 20_000, 8)) + 1j * rng.normal(size=(2, 20_000, 8))
    s /= np.linalg.norm(s, axis=2, keepdims=True)
    f = np.abs((s[0].conj() * s[1]).sum(1)) ** 2
    assert haar_divergence(f, 8, bins=40) < 0.004
    m = reuploading(1, qubits=2, layers=2)
    exact, measured = expressibility(m, pairs=2000), expressibility(m, pairs=2000, shots=200)
    assert measured["shots"] == 400_000 and exact["shots"] is None and abs(measured["divergence"] - exact["divergence"]) < 0.1
    for bad in ([], [2.0], [math.nan]):
        with pytest.raises(ValidationError):
            haar_divergence(bad, 4)
    with pytest.raises(ValidationError):
        expressibility(m, pairs=5)


def test_entanglement_of_known_states_and_from_shots():
    ghz = ghz_circuit(4).statevector()
    w = np.zeros(8)
    w[[1, 2, 4]] = 3 ** -0.5
    a, b = np.array([0.6, 0.8j]), np.array([1, 1]) / 2 ** 0.5
    assert meyer_wallach(ghz)[0] == pytest.approx(1) and meyer_wallach(w)[0] == pytest.approx(8 / 9) and meyer_wallach(np.kron(a, b))[0] == pytest.approx(0, abs=1e-12)
    flat = Model("no link", 3, 3, 1, tuple(Turn("Ry", (q,), q) for q in range(3)), (0,))
    assert entangling(flat, draws=50)["mean"] == pytest.approx(0, abs=1e-12)
    m = reuploading(1, qubits=3, layers=4)
    e, s = entangling(m, draws=400), entangling(m, draws=400, shots=100)
    assert abs(e["mean"] - s["mean"]) < 4 * math.hypot(e["standard_error"], s["standard_error"]) and s["shots"] == 120_000
    assert abs(e["mean"] - e["random_states"]) < 0.1 and e["random_states"] == 6 / 9
    # Without a bias for a product state too, although squares of noisy means are too large.
    assert abs(entangling(flat, draws=400, shots=20)["mean"]) < 0.03
    with pytest.raises(ValidationError):
        meyer_wallach(np.ones(4))
    with pytest.raises(ValidationError):
        entangling(m, shots=1)


def test_quality_numbers_next_to_trained_errors_and_classical_methods():
    x, y = signs("moons", 60, 3)
    models = [reuploading(2, qubits=q, layers=k) for q, k in ((1, 1), (2, 1), (2, 3))]
    r = quality_study(models, x, y, seeds=(0, 1), steps=30, pairs=300, shots=100)
    assert [v["weights"] for v in r["rows"]] == [m.n_weights for m in models] and r["seeds"] == [0, 1]
    assert [v["divergence"] for v in r["rows"]] == [expressibility(m, pairs=300, shots=100)["divergence"] for m in models] and r["rows"][0]["entanglement"] < 0.05 < r["rows"][2]["entanglement"]
    assert all(v["shots"] == 100 * 300 + 3 * 100 * 300 and v["hardware_circuits"] > 0 for v in r["rows"])
    assert set(r["classical"]) == {"linear ridge regression", "kernel ridge regression (RBF)"} and r["classical_better"]
    assert -1 <= r["rank_correlation"]["divergence"] <= 1 and len(describe(r).splitlines()) == 6


# ---------------------------------------------------------------- plateaus
def _deep(n):
    w, turns = 0, []
    for _ in range(2 * n):
        for q in range(n):
            turns += [Turn("Ry", (q,), w), Turn("Rz", (q,), w + 1)]
            w += 2
        turns += [Turn("CZ", (q, (q + 1) % n)) for q in range(n if n > 2 else 1)]
    return Model("deep", n, w, 1, tuple(turns), tuple(range(n)))


def test_a_made_up_plateau_is_found_and_a_flat_one_is_not():
    """Deep circuits that are read on all qubits lose their slopes; one layer does not."""
    from sansqrit.train_a28 import gradient_spread

    def shallow(n):
        return Model("shallow", n, n, 1, tuple(Turn("Ry", (q,), q) for q in range(n)), (0,))
    assert diagnose(shallow, (2, 4, 6), draws=300)["verdict"] == "trainable"
    deep = diagnose(_deep, (2, 4, 6), draws=150, shots=100)
    assert deep["verdict"] == "plateau" and deep["exponent_interval"][1] < -0.5 and "grow" in deep["advice"]
    assert [r["variance"] for r in deep["rows"]] == [r["variance"] for r in gradient_spread(_deep, (2, 4, 6), draws=150, seed=0)["rows"]]
    unread = diagnose(lambda n: Model("unread", n, 1, 1, (Turn("Ry", (1,), 0),), (0,)), (2, 3), draws=20)
    assert unread["verdict"] == "no slope at all" and unread["without_slope"] == [2, 3]
    with pytest.raises(ValidationError):
        diagnose(shallow, (3, 3), draws=20)


# ---------------------------------------------------------------- growing and pruning
def test_grown_circuits_beat_random_growth_at_a_counted_price():
    x, y = signs("moons", 120, 1)
    r = growth_study(x, y, qubits=2, max_gates=8, steps=20, seeds=(0, 1))
    t = r["table"]
    assert t["grown"]["test_error"] < t["random growth"]["test_error"] and t["grown"]["circuits"] > 0
    assert t["kernel ridge regression (RBF)"]["test_error"] < t["grown"]["test_error"]  # the classical method is better here, and the table shows it
    assert {"fixed layers", "network of equal size"} <= set(t) and len(r["runs"]) == 2 * 6
    g = grow(x, y, qubits=2, max_gates=6, steps=10, seed=0)
    h = g["history"]
    assert min(v["validation"] for v in h) == pytest.approx(h[len(g["model"].turns)]["validation"], abs=1e-4 * len(h)) and h[1]["training"] < h[0]["training"]
    assert g["model"].predict(x, g["weights"]).shape == (120,) and len(gate_pool(2, 3)) == 2 * 3 + 2 * 3 * 3 + 4
    # The weights belong to the circuit: the derivative there agrees with finite differences.
    m, w = g["model"], g["weights"]
    d = 1e-5
    e = m.predict(x, w) - y
    slope = m.gradient(x, w, (2 / len(y)) * e[:, None] * m._z)
    step = [(np.mean((m.predict(x, w + d * v) - y) ** 2) - np.mean((m.predict(x, w - d * v) - y) ** 2)) / (2 * d) for v in np.eye(len(w))]
    assert np.abs(slope - step).max() < 1e-8


def test_pruning_keeps_the_error_within_the_limit():
    x, y = signs("moons", 100, 2)
    r = prune_study(reuploading(2, qubits=2, layers=2), x, y, allowed=0.02, steps=60, seeds=(0, 1))
    t = r["table"]
    assert t["made smaller"]["gates"] < t["trained"]["gates"] and t["made smaller"]["test_error"] < t["random removal"]["test_error"]
    assert t["network, smaller"]["numbers"] < t["network"]["numbers"]
    m = reuploading(2, qubits=2, layers=2)
    w = np.random.default_rng(0).normal(size=m.n_weights)
    p = prune(m, w, x, m.predict(x, w), allowed=0.01, steps=5)
    assert p["error"][0] == pytest.approx(0, abs=1e-20) and p["error"][1] <= 0.01 and p["gates"][1] <= p["gates"][0]
    # A gate that does nothing goes first and costs nothing.
    extra = Model("extra", 2, m.n_weights + 1, 2, (*m.turns, Turn("Rz", (0,), m.n_weights)), (0,))
    one = prune(extra, np.append(w, 0.7), x, m.predict(x, w), allowed=1e-12, steps=0, max_removed=1)
    assert one["history"][0]["removed"] == "Rz" and one["error"][1] < 1e-24


def test_equal_neighbours_cancel_exactly():
    a, z = Turn("Ry", (0,), 0), Turn("CZ", (0, 1))
    m = Model("m", 3, 1, 1, (a, z, Turn("CZ", (1, 0)), Turn("CNOT", (0, 1)), Turn("Rx", (2,), 0), Turn("CNOT", (0, 1)), Turn("CNOT", (0, 1)), a, Turn("CNOT", (1, 0))), (1,))
    s = cancel_pairs(m)
    assert [t.gate for t in s.turns] == ["Ry", "Rx", "CNOT", "Ry", "CNOT"]
    assert np.abs(s.states([[0.0]], [0.8]) - m.states([[0.0]], [0.8])).max() < 1e-14


# ---------------------------------------------------------------- searching
def test_searches_have_equal_budgets_and_a_record_that_can_be_made_again():
    x, y = signs("moons", 100, 4)
    out = {k: search_circuits(x, y, method=k, qubits=2, trials=8, steps=15, gates=(2, 6), seed=1) for k in ("evolution", "random", "classical")}
    assert len({json.dumps(r["budget"]) for r in out.values()}) == 1 and all(len(r["trials"]) == 8 and all(t["steps"] == 15 for t in r["trials"]) for r in out.values())
    assert len({json.dumps(r["rows"]) for r in out.values()}) == 1 and out["classical"]["circuits"] == 0 < out["random"]["circuits"]
    r = out["evolution"]
    again = search_circuits(x, y, method="evolution", qubits=2, trials=8, steps=15, gates=(2, 6), seed=1)
    assert again["history_sha256"] == r["history_sha256"] and again["test_error"] == r["test_error"]
    child = next(t for t in r["trials"] if t["parent"] is not None)
    assert child["parent"] < child["trial"] and child["change"].split()[0] in ("add", "remove", "replace", "swap") and r["line"][-1] == r["best"]["trial"]
    from sansqrit.design_a37 import _parts
    a, b, c = _parts(100, 1)
    assert not (set(a) & set(b) | set(a) & set(c) | set(b) & set(c)) and len(a) + len(b) + len(c) == 100
    m, w = rebuild(json.loads(json.dumps(r["best"])), features=2, qubits=2, check=(x[a], y[a]))
    assert np.mean((m.predict(x[c], w) - y[c]) ** 2) == pytest.approx(r["test_error"], abs=1e-12)
    bad = copy.deepcopy(r["best"])
    bad["turns"][0]["gate"] = "Rx" if bad["turns"][0]["gate"] != "Rx" else "Rz"
    with pytest.raises(VerificationError):
        rebuild(bad, features=2, qubits=2)
    bad = copy.deepcopy(r["best"])
    bad["weights"] = [v + 0.3 for v in bad["weights"]]
    with pytest.raises(VerificationError):
        rebuild(bad, features=2, qubits=2, check=(x[a], y[a]))
    best = out["classical"]["best"]
    z = (x - x[a].mean(0)) / x[a].std(0)
    assert np.mean((net_predict(best, 2)(z[c]) - y[c]) ** 2) == pytest.approx(out["classical"]["test_error"], abs=1e-12)
    with pytest.raises(ValidationError):
        search_circuits(x, y, method="best of all")


def test_search_study_reports_classical_methods_on_the_same_rows():
    x, y = signs("moons", 80, 5)
    r = search_study(x, y, qubits=2, trials=6, steps=10, seeds=(0, 1))
    assert set(r["table"]) == {"evolution", "random", "classical", "linear ridge regression", "kernel ridge regression (RBF)"} and len(r["runs"]) == 10
    assert r["budget"] == {"trials": 6, "steps": 10} and all(len(v["history_sha256"]) == 64 for v in r["runs"] if "id" in v)


# ---------------------------------------------------------------- attention
def test_attention_has_the_right_overlaps_and_derivatives():
    net = attention_net(3, width=2, qubits=2)
    look = net.parts[0]
    rng = np.random.default_rng(0)
    x, w = rng.normal(size=(6, 2)), rng.normal(size=look.n_weights)
    s = [look.circuit(r, w).statevector() for r in x]
    want = [[[abs(np.vdot(s[3 * k + i], s[3 * k + j])) ** 2 for j in range(3)] for i in range(3)] for k in range(2)]
    assert np.abs(row_overlaps(look, x, w, 3).value - want).max() < 1e-13
    for n in (net, classical_attention_net(3, width=2, hidden=3), classical_attention_net(3, width=2, hidden=3, kernel="gaussian")):
        rows, y = rng.normal(size=(5, 6)), np.array([0.0, 1, 1, 0, 1])
        assert check_gradient(n.loss(rows, y, "classification"), *n.start(1)) < 1e-6
    assert net.circuits == 2 * 3 - 1


def test_attention_learns_the_lookup_and_a_plain_network_does_not():
    x, y = lookup_sequences(200, 3, seed=1)
    t = x.reshape(200, 4, 2)
    answer = [r[int(np.argmin(np.abs(r[:3, 0] - r[3, 0]))), 1] > 0 for r in t]
    assert np.array_equal(np.array(answer, dtype=float), y) and y.mean() == 0.5
    r = attention_study(x, y, 4, width=2, steps=200, rates=(0.1,), seeds=(0, 1))
    a = {k: v["accuracy"] for k, v in r["table"].items()}
    assert a["quantum attention"] > 0.85 and a["quantum attention"] > a["plain network"] and max(a["classical attention"], a["Gaussian attention"]) > 0.85
    assert abs(r["accuracy_with_shots"] - a["quantum attention"]) < 0.12 and r["circuits_per_row"] == 7
    sizes = list(r["numbers"].values())
    assert max(sizes) < 1.6 * min(sizes)
    net = attention_net(4, width=2)
    p = net.start(0)
    exact = net.predictor(p, "regression")(x[:4])
    assert np.abs(with_shots(net, p, x[:4], shots=4_000_000) - exact).max() < 0.02
    for bad in (lambda: attention_net(100), lambda: attention_net(0), lambda: classical_attention_net(3, kernel="cosine"), lambda: with_shots(classical_attention_net(3), p, x, shots=5), lambda: lookup_sequences(4)):
        with pytest.raises(SansqritError):
            bad()


# ---------------------------------------------------------------- derivatives through tensor trains
def _mixed(n, seed):
    rng, c = np.random.default_rng(seed), CircuitIR(n)
    p = [Parameter(f"p{k}") for k in range(5)]
    for q in range(n):
        c.append("H", [q])
    for k in range(4 * n):
        a, b = (int(v) for v in rng.choice(n, 2, replace=False))
        c.append(["RZZ", "CRy", "RXX", "CP"][k % 4], [a, b], [p[k % 5] * (0.5 + 0.1 * k) if k % 3 else p[k % 5] + p[(k + 1) % 5] / 2])
        c.append("U3", [a], [p[(k + 2) % 5], 0.3, p[(k + 3) % 5]])
        c.append("CNOT", [b, a])
    return c, rng.normal(size=5)


def test_train_derivatives_match_the_full_state_and_the_shift_rule():
    c, w = _mixed(6, 0)
    h = PauliSum(6, {"ZIIXII": 0.7, "IYIIZI": -1.1, "XXIIII": 0.4, "IIIIII": 0.2})
    order = [int(p.name[1]) for p in c.parameters]
    r = train_gradient(c, h, list(w[order]), max_bond=64)
    d, eye = 1e-5, np.eye(5)
    value = lambda v: float(np.real(np.vdot(s := c.bind(list(v)).statevector(), h.to_matrix() @ s)))
    want = [(value(w[order] + d * e) - value(w[order] - d * e)) / (2 * d) for e in eye]
    assert abs(r.value - value(w[order])) < 1e-9 and np.abs(r.gradient - want).max() < 1e-7 and r.gradient_error.max() < 1e-4
    kept = train_gradient(c, h, list(w[order]), max_bond=64, keep=True)
    assert np.abs(kept.gradient - r.gradient).max() < 1e-9 and kept.report["bytes"] > r.report["bytes"] and kept.report["kept_states"] == r.report["gates"]
    plain = _layers(6, 2)
    x = [0.3, 0.2, 0.5, 0.4]
    a = adjoint_gradient(plain, ising_model(6, 0.8), x)
    assert np.abs(np.asarray(a.gradient) - train_gradient(plain, ising_model(6, 0.8), x).gradient).max() < 1e-9


def test_wide_circuits_agree_with_the_small_part_that_matters():
    """40 qubits. The spin in the middle only sees a few neighbours, so 9 qubits have the same value and the same derivatives."""
    layers = 2
    wide, small = _layers(40, layers), _layers(9, layers)
    x = [0.3, 0.7, 0.4, 0.2]
    word = lambda n, q: "".join("Z" if k in (q, q + 1) else "I" for k in range(n))
    # In both chains the links alternate in the same order around this pair.
    a = train_gradient(wide, PauliSum(40, {word(40, 20): 1.0}), x)
    pairs = [train_gradient(small, PauliSum(9, {word(9, q): 1.0}), x) for q in (3, 4)]
    best = min(pairs, key=lambda p: abs(p.value - a.value))
    assert abs(best.value - a.value) < 1e-9 and np.abs(best.gradient - a.gradient).max() < 1e-9
    assert a.report["bytes"] < 1e7 < a.report["full_state_bytes"] and abs(a.value) > 1e-3


def test_limits_cover_what_is_cut_and_exact_refuses_to_cut():
    c, w = _mixed(8, 3)
    h = PauliSum(8, {"ZIIIIIIZ": 1.0})
    order = [int(p.name[1]) for p in c.parameters]
    full = train_gradient(c, h, list(w[order]), max_bond=256)
    cut = train_gradient(c, h, list(w[order]), max_bond=8, keep=True)
    assert cut.report["peak_bond"] <= 8 and (np.abs(cut.gradient - full.gradient) <= cut.gradient_error + full.gradient_error).all() and abs(cut.value - full.value) <= cut.value_error + full.value_error
    with pytest.raises((ResourceLimitExceeded, ExecutionModeError, ValidationError)):
        train_gradient(c, h, list(w[order]), max_bond=4, exact=True)
    with pytest.raises(ValidationError):
        train_gradient(CircuitIR(2, 1).measure(0, 0), PauliSum(2, {"ZI": 1.0}), [])
    with pytest.raises(ValidationError):
        train_gradient(c, h, [math.nan] * 5)


def test_training_an_ising_chain_beats_every_product_state():
    for n, g in ((4, 0.5), (6, 1.3)):
        assert ising_energy(n, g) == pytest.approx(np.linalg.eigvalsh(ising_model(n, g).to_matrix())[0], abs=1e-10)
    rows = gradient_study((6, 10), layers=2, steps=20, seeds=(0,))
    for r in rows:
        assert r["exact"] < r["energy"] < r["without_entanglement"] and r["difference"] <= r["limit_of_error"] + 1e-12 and r["shots"] == 0
    c, h = _layers(6, 1), ising_model(6, 1.0)
    r = minimise_energy(c, h, [0.3, 0.3], steps=20)
    assert r["energies"][-1] < r["energies"][0] and len(r["energies"]) == 21 and r["energy_error"] < 1e-6
