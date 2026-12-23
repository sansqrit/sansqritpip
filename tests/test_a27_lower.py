"""Lowered circuits against dense simulation; 500 qubits; fusion counts; traces that give the amplitude again."""
import math
import random
import tracemalloc

import numpy as np
import pytest

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.lower_a27 import SeparableState, lower
from sansqrit.quantum import CircuitIR, Parameter
from sansqrit.quantum.simulator import circuit_unitary


def random_circuit(n, gates, seed, parameters=()):
    rng = random.Random(seed)
    c = CircuitIR(n)
    for _ in range(gates):
        a = rng.sample(range(n), min(n, 3))
        angle = rng.choice(parameters) * rng.choice([1, 2]) + 0.1 if parameters and rng.random() < 0.5 else rng.uniform(-3, 3)
        k = rng.randrange(11 if n > 2 else 9 if n > 1 else 5)
        [lambda: c.h(a[0]), lambda: c.rx(angle, a[0]), lambda: c.rz(angle, a[0]), lambda: c.t(a[0]), lambda: c.x(a[0]), lambda: c.cx(a[0], a[1]), lambda: c.swap(a[0], a[1]), lambda: c.rzz(angle, a[0], a[1]), lambda: c.crx(angle, a[0], a[1]),
         lambda: c.ccx(*a), lambda: c.cswap(*a)][k]()
    return c


@pytest.mark.parametrize("seed", range(24))
def test_the_lowered_circuit_is_the_same_operation(seed):
    n = 1 + seed % 5
    c = random_circuit(n, 25, seed)
    u = circuit_unitary(c)
    for fuse, wires in ((False, 3), (True, 1), (True, 2), (True, 4)):
        p = lower(c, fuse=fuse, max_wires=wires)
        assert np.allclose(p.matrix().to_dense(), u, atol=1e-12)
        assert sorted(g for s in p.steps for g in s.sources) == list(range(len(c)))  # every gate is in exactly one step
        state, r = p.run()
        f = p.forecast()
        assert r["peak_support"] <= f["max_support"] and r["multiplications"] <= f["multiplications"] and all(a[1] <= b for a, b in zip(r["per_step"], f["after_each_step"]))
    assert len(lower(c, fuse=False).steps) == len(c)


def test_wide_registers_use_the_same_rules_as_narrow_ones():
    for seed in range(6):
        c = random_circuit(5, 30, seed)
        places = random.Random(seed).sample(range(500), 5)
        wide = CircuitIR(500)
        for i in c.instructions:
            wide.append(i.name, [places[q] for q in i.qubits], i.params)
        got, _ = lower(wide).run()
        want, _ = lower(c).run()
        move = lambda k: sum(1 << places[q] for q in range(5) if k >> q & 1)
        assert {move(k) for k in want} == set(got) and all(abs(got[move(k)] - a) < 1e-12 for k, a in want.items())


def test_a_ghz_state_of_500_qubits_has_two_exact_positions():
    c = CircuitIR(500)
    c.h(0)
    for q in range(499):
        c.cx(q, q + 1)
    tracemalloc.start()
    try:
        state, r = lower(c).run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert set(state) == {0, (1 << 500) - 1} and all(abs(a) ** 2 == pytest.approx(0.5, abs=1e-15) for a in state.values())
    assert state[0] == state[(1 << 500) - 1] and r["peak_support"] == 2 and peak < 20e6
    m = lower(c).matrix(columns=[0])
    assert m.shape == (1 << 500, 1 << 500) and m.nnz == 2


def test_permutations_and_phases_need_no_table():
    """Distant wires, phases, the inverse and the count of multiplications."""
    c = CircuitIR(500)
    c.x(499).cx(499, 3).swap(3, 250).ccx(499, 250, 0).cp(0.7, 0, 499).t(250).rz(0.4, 7)
    p = lower(c, fuse=False)
    assert all(s.branch == 1 for s in p.steps)
    state, r = p.run()
    [(k, a)] = state.items()
    assert k == 1 << 499 | 1 << 250 | 1 and a == pytest.approx(np.exp(1j * (0.7 + math.pi / 4 - 0.2)), abs=1e-14) and r["multiplications"] == len(c)
    back, _ = lower(c.inverse()).run(state=state)
    assert set(back) == {0} and back[0] == pytest.approx(1, abs=1e-14)


def test_growth_is_forecast_and_stopped():
    c = CircuitIR(400)
    for q in range(400):
        c.h(q)
    p = lower(c)
    assert p.forecast()["max_support"] == 2 ** 400
    with pytest.raises(ResourceLimitExceeded):
        p.run(max_support=1000)
    with pytest.raises(ResourceLimitExceeded):
        lower(CircuitIR(13)).matrix()


# ------------------------------------------------------------------ angles
def test_one_structure_serves_all_angles_also_at_zero():
    a, b = Parameter("a"), Parameter("b")
    c = random_circuit(4, 40, 3, (a, b))
    p = lower(c)
    rng = np.random.default_rng(0)
    for va, vb in [(0.0, 0.0), (math.pi, 0.0), (2 * math.pi, -math.pi), *rng.uniform(-4, 4, (12, 2))]:
        state, _ = p.run({"a": va, "b": vb})
        want = c.bind({"a": va, "b": vb}).statevector()
        assert np.allclose([state.get(k, 0) for k in range(16)], want, atol=1e-12)
    assert lower(c).fingerprint == p.fingerprint != lower(random_circuit(4, 40, 4, (a, b))).fingerprint
    for bad in (None, {"a": 1.0}, {"a": 1.0, "b": float("nan")}):
        with pytest.raises((ValidationError, ValueError, KeyError)):
            p.run(bad)


def test_circuits_from_the_language_the_builder_and_openqasm_lower_to_the_same_plan():
    import sansqrit
    built = CircuitIR(3)
    built.h(0).cx(0, 1).rz(0.25, 1).ccx(0, 1, 2)
    text = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\nh q[0];\ncx q[0],q[1];\nrz(0.25) q[1];\nccx q[0],q[1],q[2];\n"
    env = sansqrit.run_code("simulate(3) {\n    q = quantum_register(3)\n    H(q[0])\n    CNOT(q[0], q[1])\n    Rz(q[1], 0.25)\n    Toffoli(q[0], q[1], q[2])\n}\n")
    language = CircuitIR.from_legacy(env["last_engine"]().history, 3)
    prints = {lower(c).fingerprint for c in (built, CircuitIR.from_qasm(text), CircuitIR.from_qasm(built.to_qasm3()), language)}
    assert len(prints) == 1 and len(language) == 4
    assert np.allclose(lower(language).matrix().to_dense(), circuit_unitary(built))


# ------------------------------------------------------------------ fusion
def test_fusion_is_chosen_only_when_it_saves_work():
    c = CircuitIR(6)
    for q in range(6):
        c.h(q).t(q).h(q).s(q)
    for q in range(5):
        c.cx(q, q + 1).rz(0.3, q + 1).cx(q, q + 1)
    plain, joined = lower(c, fuse=False), lower(c, max_wires=2)
    (a, ra), (b, rb) = plain.run(), joined.run()
    assert np.allclose([a.get(k, 0) for k in range(64)], [b.get(k, 0) for k in range(64)], atol=1e-13)
    assert rb["steps"] < ra["steps"] and rb["multiplications"] < 0.6 * ra["multiplications"] and rb["peak_support"] <= ra["peak_support"]
    assert all(d["fused"] == (d["together"] < d["separate"]) for d in joined.decisions)
    full = CircuitIR(6)  # once all basis states are used, joining dense gates on different qubits saves nothing
    for q in range(6):
        full.h(q)
    for _ in range(2):
        for q in range(5):
            full.rxx(0.3, q, q + 1)
    taken = [d["fused"] for d in lower(full).decisions]
    assert True in taken and False in taken
    saved = [(lower(c, fuse=f).run()[1]["multiplications"]) for k in range(20) for c in [random_circuit(5, 40, k)] for f in (False, True)]
    assert sum(saved[1::2]) < 0.8 * sum(saved[::2])


def test_gates_that_undo_each_other_vanish_only_when_exact():
    c = CircuitIR(1)
    c.x(0).x(0)
    [s] = lower(c).steps
    assert s.rows == ((0,), (1,))
    c = CircuitIR(1)
    c.h(0).h(0)
    state, _ = lower(c).run()
    assert abs(state[0]) == pytest.approx(1, abs=1e-15) and abs(state.get(1, 0)) < 1e-15


# ------------------------------------------------------------------ provenance
@pytest.mark.parametrize("seed", range(20))
def test_a_trace_gives_the_amplitude_again(seed):
    c = random_circuit(4, 20, seed)
    for fuse in (False, True):
        p = lower(c, fuse=fuse)
        state, _ = p.run()
        for k in range(16):
            t = p.trace(k)
            assert t.replay() == pytest.approx(state.get(k, 0), abs=1e-13) and t.amplitude == state.get(k, 0)
        # Removing a gate that the trace does not name cannot change this amplitude.
        k = max(state, key=lambda q: abs(state[q]))
        t = p.trace(k)
        for g in set(range(len(c))) - set(t.gates):
            d = CircuitIR(4)
            for i, ins in enumerate(c.instructions):
                if i != g:
                    d.append(ins.name, ins.qubits, ins.params)
            assert lower(d).run()[0].get(k, 0) == pytest.approx(state[k], abs=1e-12)


def test_a_trace_names_the_source_gates_after_fusion():
    c = CircuitIR(3)
    c.x(0).h(1).cx(1, 2).z(2).h(2)
    p = lower(c)
    t = p.trace(0b001)
    assert set(t.gates) <= {0, 1, 2, 3, 4} and 0 in t.gates and 1 in t.gates and "0:X" in t.text() and t.paths >= 1
    controlled = CircuitIR(3)
    controlled.x(1).cx(0, 2)  # the control is 0, so the second gate does nothing here
    assert lower(controlled, fuse=False).trace(0b010).gates == [0]
    moved = CircuitIR(1)
    moved.x(0)
    assert lower(moved).trace(0).gates == [0] and lower(moved).trace(0).amplitude == 0  # it matters by taking the amplitude away
    cancel = CircuitIR(1)
    cancel.h(0).z(0).h(0)
    t = lower(cancel, fuse=False).trace(0)
    assert t.paths == 2 and abs(t.replay()) < 1e-15  # two paths that cancel
    with pytest.raises(ResourceLimitExceeded):
        lower(random_circuit(4, 30, 1), fuse=False).trace(3, max_terms=5)
    with pytest.raises(ValidationError):
        p.trace(8)
    assert "more lines" in lower(random_circuit(4, 30, 1), fuse=False).trace(3).text(lines=3)


# ------------------------------------------------------------------ registers that fall apart
def test_500_qubits_in_superposition_are_stored_as_factors():
    rng = np.random.default_rng(1)
    angles = rng.uniform(0, math.pi, 500)
    c = CircuitIR(500)
    for q, a in enumerate(angles):
        c.ry(float(a), q).rz(0.3, q)
    s = SeparableState(c)
    want = np.sin(angles / 2) ** 2
    assert s.stored == 1000 and np.allclose([s.marginal(q) for q in range(500)], want, atol=1e-14)
    shots = s.sample(20000, seed=3)
    from scipy.stats import binom
    n = shots.sum(0).astype(int)
    tail = 2 * np.minimum(binom.cdf(n, 20000, want), binom.sf(n - 1, 20000, want))  # exact, also where a value is very rare
    assert shots.shape == (20000, 500) and tail.min() > 1e-6 and 0.4 < np.median(tail) < 0.6
    bits = "".join("1" if a > math.pi / 2 else "0" for a in angles)
    assert s.probability(bits) == pytest.approx(math.prod(max(p, 1 - p) for p in want), rel=1e-9)


def test_groups_agree_with_the_full_state():
    c = CircuitIR(7)
    c.h(0).cx(0, 4).ry(0.7, 2).crx(0.9, 2, 5).x(6).h(3).t(3).h(3).measure_all()
    s = SeparableState(c)
    assert s.groups == [[0, 4], [1], [2, 5], [3], [6]]
    c.instructions = [i for i in c.instructions if i.is_gate]
    p = np.abs(c.statevector()) ** 2
    for k in range(128):
        assert s.probability("".join(str(k >> q & 1) for q in range(7))) == pytest.approx(p[k], abs=1e-14)
    big = CircuitIR(30)
    for q in range(30):
        big.h(q)
    for q in range(29):
        big.cz(q, q + 1)
    with pytest.raises(ResourceLimitExceeded, match="connected"):
        SeparableState(big)
    for bad in (lambda: s.probability("01"), lambda: s.marginal(9)):
        with pytest.raises(ValidationError):
            bad()
    with pytest.raises(ResourceLimitExceeded):
        s.sample(10 ** 9)


def test_what_is_not_a_gate_is_refused():
    c = CircuitIR(2, 2)
    c.h(0).measure(0, 0).h(0)
    d = CircuitIR(2)
    d.reset(0)
    e = CircuitIR(9)
    e.mcx(list(range(8)), 8)
    for bad in (c, d, e, "x"):
        with pytest.raises((ValidationError, ResourceLimitExceeded)):
            lower(bad)
    ok = CircuitIR(2)
    ok.h(0).barrier().cx(0, 1).measure_all()
    assert set(lower(ok).run()[0]) == {0, 3}
    for bad in ({}, {4: 1.0}, {0: float("inf")}):
        with pytest.raises(ValidationError):
            lower(ok).run(state=bad)
