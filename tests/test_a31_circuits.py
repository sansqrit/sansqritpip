"""Alpha 31: cut circuits, derivatives through measurements, explained equivalence, sweeps, honest accounts and studies of forms."""
import numpy as np
import pytest

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.quantum.circuit_ir import INSTRUCTION_SET, CircuitIR
from sansqrit.quantum.matrices import gate_matrix
from sansqrit.quantum.observables import PauliSum
from sansqrit.quantum.parameters import Parameter

NAMES = list(INSTRUCTION_SET)


def random_circuit(rng, n, gates, make=None, phase=.4):
    c = CircuitIR(n, global_phase=phase)
    for _ in range(gates):
        g = NAMES[rng.integers(len(NAMES))]
        k, p = INSTRUCTION_SET[g]
        c.append(g, rng.permutation(n)[:k or 3].tolist(), [make(rng) if make else float(rng.uniform(-3, 3)) for _ in range(p)])
    return c


def pauli_mean(psi, n, word):
    m = np.eye(1)
    for q in reversed(range(n)):
        m = np.kron(m, {"I": np.eye(2), "X": [[0, 1], [1, 0]], "Y": [[0, -1j], [1j, 0]], "Z": np.diag([1, -1])}[word.get(q, "I")])
    return float(np.vdot(psi, m @ psi).real)


# ------------------------------------------------------------------ partition
def test_cut_circuits_give_the_whole_answer():
    from sansqrit import partition_a31 as p
    sliced = answered = 0
    for s in range(40):
        rng = np.random.default_rng(s)
        n = int(rng.integers(3, 8))
        c = random_circuit(rng, n, int(rng.integers(3, 12)))
        parts = int(rng.integers(2, min(4, n) + 1))
        home = np.concatenate([np.arange(parts), rng.integers(parts, size=n - parts)])
        rng.shuffle(home)
        groups = [np.flatnonzero(home == g).tolist() for g in range(parts)]
        word = {q: str(rng.choice(list("IXYZ"))) for q in range(n)}
        psi = c.statevector()
        try:
            a = p.amplitudes(c, list(range(1 << n)), groups=groups, max_bytes=int(rng.choice([60_000, 1 << 28])))
            m = p.mean(c, word, groups=groups, max_bytes=int(rng.choice([200_000, 1 << 28])))
        except ResourceLimitExceeded:
            continue
        answered += 1
        sliced += a.plan.slices > 1
        assert np.abs(a.values - psi).max() < 1e-12 and abs(m.value - pauli_mean(psi, n, word)) < 1e-12
    assert answered >= 35 and sliced >= 3


def test_wide_circuits_are_cut_by_the_planner_itself():
    from sansqrit import partition_a31 as p
    from sansqrit.planner_a31 import execute
    c = CircuitIR(60)
    for k in range(4):
        for q in range(60):
            c.append("Ry", [q], [.1 * q + k])
        for q in range(k % 2, 59, 2):
            c.append("CZ", [q, q + 1])
    r = p.amplitudes(c, [0, 1, 2], max_group=15)
    assert max(map(len, r.plan.groups)) <= 15 and sorted(q for g in r.plan.groups for q in g) == list(range(60)) and r.plan.terms > 1
    other = execute(c, "amplitude", basis=(0, 1, 2)).value
    assert np.allclose(r.values, [other[k] for k in (0, 1, 2)], rtol=1e-9, atol=0)
    assert p.mean(c, {30: "Z"}, max_group=12).value == pytest.approx(execute(c, "expectation", observable={30: "Z"}).value, abs=1e-10)
    dense = CircuitIR(12)
    for k in range(12):
        for q in range(12):
            dense.append("U3", [q], [.3, .4, .5]).append("CNOT", [q, (q + 1 + k) % 12]) if (q + 1 + k) % 12 != q else None
    with pytest.raises(ResourceLimitExceeded):
        p.plan_partition(dense, max_group=4, max_bytes=100_000, max_slices=4)
    with pytest.raises(ValidationError):
        p.plan_partition(c, groups=[[0, 1], [1, 2]])
    for row in p.partition_study():
        assert row["amplitude_difference"] < 1e-12 and row["mean_difference"] < 1e-12


# ------------------------------------------------------------------ derivatives
def test_shift_rules_are_exact_for_every_gate():
    from sansqrit.qnode_a31 import shift_rule
    rng = np.random.default_rng(0)
    for g, (k, p) in INSTRUCTION_SET.items():
        for j in range(p):
            k, x, e = k or 3, rng.uniform(-3, 3, p), np.eye(p)[j]
            v = rng.normal(size=1 << k) + 1j * rng.normal(size=1 << k)
            v /= np.linalg.norm(v)
            o = rng.normal(size=(1 << k,) * 2) + 1j * rng.normal(size=(1 << k,) * 2)
            o = o + o.conj().T

            def value(t):
                y = gate_matrix(g, tuple(t), k) @ v
                return np.vdot(y, o @ y).real
            h = 1e-3  # fourth order
            slope = (8 * (value(x + h * e) - value(x - h * e)) - value(x + 2 * h * e) + value(x - 2 * h * e)) / 12 / h
            assert sum(w * value(x + u * e) for u, w in shift_rule(g, p)) == pytest.approx(slope, abs=1e-6), g


def differences(f, w, h=1e-5):
    return [np.stack([(np.asarray(a) - b) / 2 / h for a, b in ((f(w + e)[k], f(w - e)[k]) for e in np.eye(len(w)) * h)], -1) for k in range(len(f(w)))]


def test_functions_of_circuits_know_their_derivatives():
    from sansqrit.qnode_a31 import mean, probabilities, qnode, variance

    @qnode(3)
    def f(c, w, x):
        c.append("Ry", [0], [w[0] * x]).append("CRx", [0, 1], [np.sin(w[1])]).append("CU", [1, 2], [w[2], w[0] ** 2, x + w[1], w[1] * .5][:INSTRUCTION_SET["CU"][1]]).append("RZZ", [0, 2], [w[2] / 2])
        c.append("U3", [1], [w[0], .3, np.tan(w[1] / 4) * w[2]]).h(2)
        return mean(PauliSum(3, {"ZXI": .5, "IYZ": -1.2})), variance({0: "Z", 2: "X"}), probabilities([2, 0])
    w, x = np.array([.4, -.9, 1.3]), .7
    for a, b in zip(f.jacobian(w, x), differences(lambda t: f(t, x), w)):
        assert np.shape(a) == np.shape(b) and np.abs(a - b).max() < 1e-8
    for a, b in zip(f.jacobian(w, x, argument=1), differences(lambda t: f(w, t[0]), np.array([x]))):
        assert np.abs(np.ravel(a) - np.ravel(b)).max() < 1e-8
    exact, r = f.report(w, x), f.with_shots(3000, seed=3).report(w, x)
    z = np.concatenate([((np.asarray(a) - b) / np.maximum(s, 1e-9)).ravel() for a, b, s in zip(r.jacobian, exact.jacobian, r.jacobian_errors)])
    assert r.runs > exact.runs and np.abs(z).max() < 5 and np.sqrt((z ** 2).mean()) < 2
    assert all(np.all(np.asarray(s) == 0) for s in exact.jacobian_errors)


def test_derivatives_go_through_measurements_and_corrections():
    from sansqrit.qnode_a31 import mean, probabilities, qnode, results, variance

    @qnode(3, clbits=2)
    def teleport(c, a):
        c.append("Ry", [0], [a]).h(1).cx(1, 2).cx(0, 1).h(0).measure(0, 0).measure(1, 1)
        c.append("X", [2], condition=(1, 1)).append("Z", [2], condition=(0, 1))
        return mean({2: "Z"}), results([0, 1])
    value, slope = teleport(.7), teleport.jacobian(.7)
    assert value[0] == pytest.approx(np.cos(.7), abs=1e-12) and np.ravel(slope[0])[0] == pytest.approx(-np.sin(.7), abs=1e-12)
    assert np.allclose(value[1], .25) and np.abs(slope[1]).max() < 1e-12
    for s in range(15):
        def build(c, w):
            rng, k = np.random.default_rng(s), 0
            for _ in range(12):
                u, cond = rng.random(), (int(rng.integers(2)), int(rng.integers(2))) if rng.random() < .3 else None
                if u < .2:
                    c.append("measure", [int(rng.integers(3))], clbits=[int(rng.integers(2))], condition=cond)
                elif u < .3:
                    c.append("reset", [int(rng.integers(3))], condition=cond)
                else:
                    g = NAMES[rng.integers(len(NAMES))]
                    a, p = INSTRUCTION_SET[g]
                    c.append(g, rng.permutation(3)[:a or 3].tolist(), [w[(k + j) % 4] * (1 + j) + .1 * j for j in range(p)], condition=cond)
                    k += p
            return mean(PauliSum(3, {"ZZZ": .4, "XXX": .5, "YII": 1.})), variance({0: "X"}), probabilities([1]), results([1, 0])
        f, w = qnode(3, clbits=2, max_branches=4096)(build), np.random.default_rng(s + 99).uniform(-2, 2, 4)
        for a, b in zip(f.jacobian(w), differences(f, w)):
            assert np.abs(a - b).max() < 1e-6, s


def test_a_classical_loop_around_a_circuit_is_differentiated():
    from sansqrit.autodiff_a28 import check_gradient, stack, tanh
    from sansqrit.qnode_a31 import circuit_slopes, mean, qnode

    @qnode(2)
    def layer(c, w, x):
        for q in range(2):
            c.append("Ry", [q], [x[q]])
        c.cx(0, 1).append("Rx", [0], [w[0]]).append("CRz", [0, 1], [w[1]])
        return mean({0: "Z"}), mean({1: "X"})

    def loss(w, m):
        h = tanh(m)
        for _ in range(3):
            h = tanh(stack(layer(w, h)))
        return (h * h).sum()
    gap = check_gradient(loss, np.array([.3, .8]), np.array([.5, -.2]))
    assert (max(gap) if isinstance(gap, (list, tuple)) else gap) < 1e-6
    a = Parameter("a")
    value, slope = circuit_slopes(CircuitIR(1).append("Ry", [0], [2 * a]), {0: "Z"}, [.4])
    assert value == pytest.approx(np.cos(.8)) and slope[0] == pytest.approx(-2 * np.sin(.8))


def test_what_a_quantum_function_refuses():
    from sansqrit.qnode_a31 import counts, mean, qnode

    @qnode(1)
    def f(c, a):
        c.append("Ry", [0], [a])
        return counts()
    assert sum(f.with_shots(100, seed=1)(.3).values()) == 100
    with pytest.raises((ValidationError, FeatureNotAvailableError)):
        f.jacobian(.3)
    with pytest.raises((ValidationError, ResourceLimitExceeded)):
        qnode(30)(lambda c, a: mean({0: "Z"}))(.1)

    @qnode(1, clbits=1, max_branches=4)
    def long(c, a):
        for _ in range(6):
            c.append("Ry", [0], [a]).measure(0, 0)
        return mean({0: "Z"})
    with pytest.raises(ResourceLimitExceeded):
        long(.3)
    with pytest.raises(ValidationError):
        qnode(1)(lambda c, a: 5)(.1)


@pytest.mark.parametrize("method", ["parameter-shift", "backprop"])
def test_values_and_derivatives_agree_with_pennylane(method):
    qml = pytest.importorskip("pennylane")
    from pennylane import numpy as pnp

    from sansqrit.qnode_a31 import mean, probabilities, qnode, variance

    @qnode(3)
    def f(c, w, x):
        c.append("Ry", [0], [w[0] * x]).append("CRx", [0, 1], [np.sin(w[1])]).append("Rz", [1], [w[0] ** 2]).append("RZZ", [0, 2], [w[2] / 2]).append("CRz", [1, 2], [w[2] * w[0]])
        c.append("Rx", [2], [w[1]]).cx(2, 0).append("CP", [0, 1], [w[2]]).h(1)
        return mean({0: "Z", 1: "X"}), variance({2: "Y"}), probabilities([1, 0])
    outputs = [lambda: qml.expval(qml.Z(0) @ qml.X(1)), lambda: qml.var(qml.Y(2)), lambda: qml.probs([1, 0])]
    rng = np.random.default_rng(0)
    w, x = rng.uniform(-2, 2, 3), .7
    for value, a, b, o in zip(f(w, x), f.jacobian(w, x), f.jacobian(w, x, argument=1), outputs):
        @qml.qnode(qml.device("default.qubit"), diff_method=method)
        def g(w, x):
            qml.RY(w[0] * x, 0)
            qml.CRX(qml.math.sin(w[1]), [0, 1])
            qml.RZ(w[0] ** 2, 1)
            qml.IsingZZ(w[2] / 2, [0, 2])
            qml.CRZ(w[2] * w[0], [1, 2])
            qml.RX(w[1], 2)
            qml.CNOT([2, 0])
            qml.ControlledPhaseShift(w[2], [0, 1])
            qml.Hadamard(1)
            return o()
        pw, px = pnp.array(w, requires_grad=True), pnp.array(x, requires_grad=True)
        ja, jb = qml.jacobian(g)(pw, px)
        assert np.abs(np.asarray(g(pw, px)) - value).max() < 1e-12 and np.abs(ja - a).max() < 1e-12 and np.abs(np.ravel(jb) - np.ravel(b)).max() < 1e-12


# ------------------------------------------------------------------ forms
def test_equal_circuits_are_explained_step_by_step():
    from sansqrit.compiler import compile_circuit
    from sansqrit.forms_a31 import circuit_origin, explain_forms
    from sansqrit.synthesis_a22 import lower_to_cnot
    a = CircuitIR(3).h(0).cx(0, 1).append("SWAP", [1, 2]).append("Rz", [0], [.3]).append("Rz", [0], [.4]).h(1).h(1)
    b = CircuitIR(3).h(0).append("Rz", [0], [.7]).cx(0, 1).cx(1, 2).cx(2, 1).cx(1, 2)
    r = explain_forms(a, b)
    assert r.equal and len(r.steps) == 2 and "SWAP" in r.text and all(s.difference < 1e-12 for s in r.steps)
    assert not explain_forms(a, CircuitIR(3).h(0)).equal
    for s in range(12):
        rng = np.random.default_rng(s)
        n = int(rng.integers(3, 5))
        c = random_circuit(rng, n, 8, phase=0.0)
        d = lower_to_cnot(c)
        r = explain_forms(c, d)
        assert r.equal and max(x.difference for x in r.steps) < 1e-9, s
        e = CircuitIR(n, instructions=list(d.instructions), global_phase=d.global_phase)
        assert not explain_forms(c, e.append("Rx", [0], [.01])).equal
    k = compile_circuit(a)
    assert explain_forms(a, k).equal and circuit_origin(k) != "unavailable" and circuit_origin(a) == "unavailable"
    with pytest.raises((ValidationError, ResourceLimitExceeded)):
        explain_forms(CircuitIR(9).h(0), CircuitIR(9).h(0))


# ------------------------------------------------------------------ sweeps and accounts
def test_a_sweep_equals_each_row_alone():
    from sansqrit.sweep_a31 import Sweep, batch_matrices
    rng = np.random.default_rng(0)
    for g, (k, p) in INSTRUCTION_SET.items():
        if p:
            a = rng.uniform(-9, 9, (5, p))
            assert max(np.abs(m - gate_matrix(g, tuple(x), k or 3)).max() for m, x in zip(batch_matrices(g, a, k or 3), a)) < 1e-13
    for s in range(25):
        rng = np.random.default_rng(s)
        ps = [Parameter(x) for x in "abc"]
        c = random_circuit(rng, int(rng.integers(3, 7)), 14, lambda r: [float(r.uniform(-3, 3)), ps[r.integers(3)], ps[0] * ps[1] + .2][r.integers(3)])
        used = sorted(c.parameters, key=lambda x: x.name)
        v = rng.uniform(-3, 3, (4, len(used)))
        states = Sweep(c, fuse=int(rng.integers(1, 5))).states(v)
        for row, got in zip(v, states):
            assert np.abs(got - (c.bind(dict(zip(used, row.tolist()))) if used else c).statevector()).max() < 1e-12


def test_prepared_sweeps_are_kept_and_measured():
    from sansqrit.cache_a31 import WorkCache
    from sansqrit.sweep_a31 import compiled_sweep, sweep_study
    a, b = Parameter("a"), Parameter("b")
    c = CircuitIR(3).h(0).cx(0, 1).append("Ry", [1], [a]).append("RZZ", [1, 2], [a * b]).h(2)
    box = WorkCache(policy="recent")
    one = compiled_sweep(c, cache=box)
    assert compiled_sweep(c, cache=box) is one and compiled_sweep(c.copy().h(1), cache=box) is not one
    rows = np.random.default_rng(1).uniform(-2, 2, (7, 2))
    o = PauliSum(3, {"ZXI": .5, "IYZ": -1.2})
    want = [float(np.vdot(psi, o.to_matrix() @ psi).real) for psi in one.states(rows)]
    assert np.allclose(one.expectations(rows, o), want, atol=1e-12)
    counts = one.counts(rows, 4000, seed=1)
    p = np.abs(one.states(rows)) ** 2
    for row, prob in zip(counts, p):
        f = np.zeros(8)
        for k, m in row.items():
            f[int(k, 2)] = m / 4000
        assert np.abs(f - prob).sum() / 2 < .08
    for bad in (np.ones((2, 3)), [[np.nan, 1.0]]):
        with pytest.raises(ValidationError):
            one.states(bad)
    study = sweep_study(qubits=(4, 6), rows=30)
    assert len(study) == 2 and all(r["largest_difference"] < 1e-12 for r in study)


def test_an_account_covers_loading_running_and_reading():
    from sansqrit.sweep_a31 import Timing, account
    t = Timing(3e-8, 3e-7, 1e-6, 2e-4, .5, .3, .00035)
    body = CircuitIR(3).h(0).cx(0, 1).append("RZZ", [1, 2], [.7]).append("Rx", [2], [.4])
    o = PauliSum(3, {"ZZI": 1., "IXX": .5, "YIY": -.7, "III": 2.})
    over = 0
    for s in range(20):
        r = account(np.random.default_rng(s).normal(size=8), body, o, precision=.1, timing=t, seed=s)
        over += r["reached_error"] > .1
    assert over <= 3  # 5 % are allowed
    table = r["table"]
    assert len(table) >= 3 and sum(x["seconds"] for x in table) == pytest.approx(r["seconds"])
    finer = account(np.arange(1.0, 9), body, o, precision=.05, timing=t, check=False)
    rough = account(np.arange(1.0, 9), body, o, precision=.1, timing=t, check=False)
    assert 3 < finer["shots"] / rough["shots"] < 5 and finer["seconds"] > rough["seconds"]  # half the error, four times the shots
    with pytest.raises(ValidationError):
        account([1.0, 2.0], body, precision=0, timing=t)
    small = account([.1, .5, 2., 1.], CircuitIR(2).h(0), precision=.05, timing=t)  # four numbers on two qubits need another encoding
    assert small["encoding"] == "amplitude" and small["reached_error"] <= .05
    with pytest.raises(ValidationError, match="angle"):
        account([.1, .5, 2., 1.], CircuitIR(2).h(0), precision=.05, timing=t, encoding="angle")


# ------------------------------------------------------------------ studies
def test_families_in_all_forms_are_right_or_say_why_not():
    from sansqrit.study_a31 import FAMILIES, FORMS, family_study, schmidt_ranks
    rows = family_study(widths=[6], seed=1)
    assert {r["family"] for r in rows} == set(FAMILIES) and {r["form"] for r in rows} == set(FORMS)
    done = [r for r in rows if not r["failure"]]
    assert len(done) > len(rows) / 2 and all(r["error"] is None or r["error"] < 1e-6 for r in done)
    assert all(len(r["failure"]) > 5 for r in rows if r["failure"])
    ghz = CircuitIR(5).h(0)
    for q in range(4):
        ghz.cx(q, q + 1)
    assert schmidt_ranks(ghz.statevector()) == [2] * 4
    assert set(schmidt_ranks(CircuitIR(4).h(0).h(2).statevector())) == {1}


def test_bonds_grow_and_cutting_them_stays_under_the_bound():
    from sansqrit.study_a31 import bond_growth
    rows = bond_growth(qubits=8, depths=(1, 4, 8), limits=(2, 4, 8))
    assert [r["schmidt_rank"] for r in rows] == sorted(r["schmidt_rank"] for r in rows) and rows[-1]["schmidt_rank"] == 16
    for r in rows:
        errors = [v["error"] for _, v in sorted(r["cut"].items())]
        assert all(v["error"] <= v["bound"] + 1e-9 for v in r["cut"].values()) and errors == sorted(errors, reverse=True)
    assert max(v["error"] for v in rows[-1]["cut"].values()) > .1  # cutting is not harmless


def test_clifford_circuits_match_and_other_gates_are_refused():
    from sansqrit.study_a31 import clifford_study
    r = clifford_study(widths=(4, 8, 60), shots=2000, words=20)
    assert r["refusal_of_T"] and all(x["largest_mean_error"] < 1e-9 and x["means_checked"] >= 10 for x in r["rows"])


# ------------------------------------------------------------------ choice of a backend
def test_only_backends_that_fit_circuit_and_budget_are_offered():
    from datetime import datetime, timedelta, timezone

    from sansqrit.device_a24 import BackendOffer, choose_backend
    from sansqrit.provider_contracts import ProviderCapability
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    def offer(name, qubits, shot, queue, age=0, gates=("H", "CNOT", "X")):
        return BackendOffer("example", ProviderCapability(name, "1", qubits, 1000, 10_000, gates, local=False), 0.0 if shot is not None else None, shot, queue_seconds=queue, observed_at=(now - timedelta(days=age)).isoformat(), source="test")
    offers = [offer("small", 2, .001, 1), offer("dear", 10, 1.0, 1), offer("fair", 10, .002, 500), offer("cheap", 10, .003, 5), offer("unknown", 10, None, 5), offer("stale", 10, .0001, 5, age=9), offer("other gates", 10, .001, 1, gates=("X",))]
    c = CircuitIR(4, 4).h(0).cx(0, 1).cx(1, 2).cx(2, 3)
    r = choose_backend(c, offers, shots=1000, max_cost=5.0, max_wait_seconds=60, now=now)
    assert [x["backend"] for x in r["accepted"]] == ["cheap"]
    why = {x["backend"]: " ".join(x["reasons"]) for x in r["rejected"]}
    assert set(why) == {"small", "dear", "fair", "unknown", "stale", "other gates"} and "limit is 5" in why["dear"] and "unknown" in why["unknown"] and "queue" in why["fair"]
    assert [x["backend"] for x in choose_backend(c, offers, shots=1000, max_cost=5.0, now=now)["accepted"]] == ["fair", "cheap"]
    assert not choose_backend(c, offers, shots=1000, now=now)["accepted"]  # the budget is zero unless you name one
