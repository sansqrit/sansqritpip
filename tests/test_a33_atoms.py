"""Neutral atoms: known energies and oscillations, Amazon's simulator as an independent reference, and moves that are replayed."""
import math

import numpy as np
import pytest

from sansqrit.atoms_a33 import (C6_RUBIDIUM_70S, AtomLimits, AtomModel, AtomProgram, MoveProfile, arrangement, blockade_radius, check_moves, compile_moves, fill, independent_set_program, largest_set)
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.quantum import CircuitIR


def flat(positions, amplitude, detuning, duration, **k):
    return AtomProgram(positions, [(0, amplitude), (duration, amplitude)], [(0, detuning), (duration, detuning)], **k)


# ------------------------------------------------------------------ energies and oscillations
def test_energies_of_one_and_two_atoms():
    w, d = 3.0, 1.7
    one = AtomModel(flat([(0, 0)], w, d, 1)).spectrum(w, d)
    assert np.allclose(one, [-d / 2 - math.hypot(w, d) / 2, -d / 2 + math.hypot(w, d) / 2])
    r = 7.0
    v = C6_RUBIDIUM_70S / r**6
    two = AtomModel(flat([(0, 0), (r, 0)], w, d, 1)).spectrum(w, d)
    # one state does not mix with the light; the other three form a matrix of the symmetric states
    s = np.linalg.eigvalsh([[0, w / math.sqrt(2), 0], [w / math.sqrt(2), -d, w / math.sqrt(2)], [0, w / math.sqrt(2), v - 2 * d]])
    assert np.allclose(two, np.sort([*s, -d]))
    # without light: energies are detuning and interaction only
    p = flat(arrangement("chain", 4, 6.0), 0, d, 1)
    m = AtomModel(p)
    k = int(np.nonzero(m.states == 0b1011)[0][0])
    assert m.energy[k] == pytest.approx(C6_RUBIDIUM_70S * (1 / 6**6 + 1 / 12**6 + 1 / 18**6))


def test_blocked_atoms_oscillate_together_and_faster():
    w = 2.0
    assert blockade_radius(w) == pytest.approx((5.42e6 / 2) ** (1 / 6))
    for n in (1, 2, 3):
        p = flat(arrangement("chain", n, 1.0) if n < 3 else arrangement("triangle", 2, 1.0)[:3], w, 0, math.pi / (w * math.sqrt(n)))
        m = AtomModel(p)
        v = m.run()
        assert m.densities(v).sum() == pytest.approx(1, abs=1e-3)  # after a pi pulse of the faster oscillation exactly one is excited
        small = AtomModel(p, blockade=3.0)
        assert len(small.states) == n + 1 and np.allclose(small.densities(small.run()), m.densities(v), atol=2e-3)
    far = flat([(0, 0), (60, 0)], w, 0, math.pi / w)
    assert AtomModel(far).densities(AtomModel(far).run()).sum() == pytest.approx(2, abs=1e-3)


def test_time_steps_converge_with_the_square():
    p = independent_set_program(arrangement("chain", 3, 5.5), duration=1.0)
    m = AtomModel(p)
    exact = m.run(steps=6400)
    errors = [np.linalg.norm(m.run(steps=k) - exact) for k in (200, 400, 800)]
    assert all(3.5 < a / b < 4.6 for a, b in zip(errors, errors[1:])) and np.linalg.norm(exact) == pytest.approx(1)


def test_against_the_simulator_of_amazon_braket():
    pytest.importorskip("braket.ahs")
    from braket.devices import LocalSimulator
    p = AtomProgram([(0, 0), (5.7, 0), (0, 6.3), (6.1, 6.6)], [(0, 0), (0.3, 9.0), (1.2, 9.0), (1.5, 0)], [(0, -20.0), (0.4, -11.0), (1.5, 18.0)], [(0, 0.0), (0.7, 1.1)])
    assert p.problems() == []
    shots = 20_000
    # the simulator has exp(+i phase) at the step up, the published formula of the device has it at the step down
    negative = AtomProgram(p.positions, p.amplitude, p.detuning, [(t, -v) for t, v in p.phase])
    task = LocalSimulator("braket_ahs").run(negative.to_braket(), shots=shots, steps=1600)
    # their result: 1 for an atom at rest, 0 for a lost (excited) one
    seen = {}
    for m in task.result().measurements:
        assert m.pre_sequence.sum() == 4
        key = "".join(str(1 - int(b)) for b in m.post_sequence)
        seen[key] = seen.get(key, 0) + 1
    model = AtomModel(p)
    exact = {"".join(str(int(s) >> k & 1) for k in range(4)): q for s, q in zip(model.states, np.abs(model.run(steps=1500)) ** 2)}
    assert max(exact.values()) < 0.9 and sum(q > 0.02 for q in exact.values()) >= 3
    for key, q in exact.items():
        assert abs(seen.get(key, 0) - shots * q) < 5 * math.sqrt(shots * q * (1 - q)) + 6, key


# ------------------------------------------------------------------ geometry
def test_arrangements_have_the_right_neighbours():
    def neighbours(kind, size):
        p = flat(arrangement(kind, size, 5.0), 1, 0, 1)
        r = p.distances() + np.diag(np.full(p.atoms, np.inf))
        assert r.min() == pytest.approx(5.0)
        return p.atoms, int((r < 5.0 * 1.01).sum(axis=1).max())
    assert neighbours("chain", 6) == (6, 2) and neighbours("ring", 7) == (7, 2) and neighbours("square", 4) == (16, 4) and neighbours("triangle", 4) == (16, 6) and neighbours("honeycomb", 4) == (32, 3)


def test_limits_name_every_problem():
    limits = AtomLimits(width=75, height=76, closest=4, longest=4, max_amplitude=15.8, max_detuning=125, max_amplitude_slope=250, max_detuning_slope=2500, max_atoms=5)
    assert independent_set_program(arrangement("chain", 5, 6.0)).problems(limits) == []
    bad = AtomProgram(arrangement("chain", 30, 3.0), [(0, 1), (0.01, 20), (5, 0)], [(0, -200), (0.01, 100), (5, 0)])
    text = "; ".join(bad.problems(limits))
    for word in ("30 atoms", "87 by 0", "3 um apart", "takes 5 us", "amplitude reaches 20", "detuning reaches 200", "amplitude changes by 1900", "detuning changes by 3e+04", "start and end at 0"):
        assert word in text, (word, text[-400:])


def test_programs_survive_the_file_and_wrong_ones_are_refused():
    p = AtomProgram([(0, 0), (5, 1)], [(0, 0), (1, 3), (2, 0)], [(0, -1), (2, 1)], [(0, 0), (1, 0.5)])
    q = AtomProgram.from_json(p.to_json())
    assert q.to_json() == p.to_json() and np.allclose(AtomModel(q).run(), AtomModel(p).run()) and p.light(1.5) == (1.5, 0.5, 0.5)
    for f in (lambda: AtomProgram.from_json("{}"), lambda: AtomProgram.from_json("x"), lambda: AtomProgram([(0, 0)], [(0, 0), (1, 1)], [(0, 0), (2, 1)]), lambda: AtomProgram([(0, 0)], [(0, -1), (1, 0)], [(0, 0), (1, 1)]),
              lambda: AtomProgram([(0,)], [(0, 0), (1, 1)], [(0, 0), (1, 1)]), lambda: AtomProgram([(0, 0)], [(1, 0), (2, 1)], [(0, 0), (2, 1)]), lambda: blockade_radius(0), lambda: arrangement("cube", 2, 1), lambda: AtomModel(p).run(steps=0)):
        with pytest.raises(ValidationError):
            f()
    with pytest.raises(ResourceLimitExceeded):
        AtomModel(flat(arrangement("chain", 20, 5.0), 1, 0, 1), max_states=1000)
    close = flat(arrangement("chain", 10, 1.0), 1, 0, 1)
    with pytest.raises(ResourceLimitExceeded, match="blockade"):
        AtomModel(close).run()
    m = AtomModel(close, blockade=1.5)
    assert len(m.states) == 144 and np.linalg.norm(m.run(steps=20)) == pytest.approx(1)


# ------------------------------------------------------------------ problems solved by atoms
def test_slow_light_finds_the_largest_independent_set():
    p = independent_set_program(arrangement("chain", 7, 5.5), duration=6.0)
    assert p.problems() == []
    m = AtomModel(p)
    v = m.run(steps=600)
    best = largest_set(p, 6.0)
    counts, r = m.sample(v, 2000, seed=1), p.distances() + np.diag(np.full(7, np.inf))
    good = sum(c for k, c in counts.items() if k.count("1") == best and all(r[a, b] > 6 for a in range(7) for b in range(a) if k[a] == k[b] == "1"))
    fast = AtomModel(independent_set_program(arrangement("chain", 7, 5.5), duration=0.2))
    weight = lambda model, state: sum(q for s, q in zip(model.states, np.abs(state) ** 2) if int(s).bit_count() == best)
    assert best == 4 and good / 2000 > 0.75 and sum(counts.values()) == 2000 and weight(m, v) > weight(fast, fast.run()) + 0.3
    # bent around corners the same chain has excited pairs at 7.8 um that repel strongly: the largest set is no longer the lowest energy
    bent = AtomModel(independent_set_program([(0, 5.5), (0, 0), (5.5, 0), (11, 0), (11, 5.5), (11, 11), (5.5, 11)], duration=6.0))
    assert largest_set(bent.program, 6.0) == 4 and weight(bent, bent.run(steps=600)) < 0.05
    rng = np.random.default_rng(3)
    for _ in range(5):  # against trying all groups
        q = flat(rng.uniform(0, 20, (9, 2)), 1, 0, 1)
        d = q.distances()
        assert largest_set(q, 7.0) == max(s.bit_count() for s in range(512) if all(d[a, b] >= 7 for a in range(9) for b in range(a) if s >> a & s >> b & 1))


def test_holes_are_filled_with_the_shortest_moves():
    sites, rng = arrangement("square", 6, 5.0), np.random.default_rng(2)
    loaded = [int(k) for k in np.nonzero(rng.random(36) < 0.6)[0]]
    targets = [int(k) for k in range(36) if sites[k][0] in (10, 15) and sites[k][1] in (5, 10, 15, 20)]
    r = fill(loaded, sites, targets)
    now = (set(loaded) - {a for a, _ in r["moves"]}) | {b for _, b in r["moves"]}
    assert set(targets) <= now and len(now) == len(loaded) and len(r["unused"]) == len(loaded) - 8
    with pytest.raises(ResourceLimitExceeded, match="load again"):
        fill(loaded[:3], sites, targets)
    with pytest.raises(ValidationError):
        fill([1, 1], sites, [2])


# ------------------------------------------------------------------ gates by moving
def random_circuit(rng, n, size):
    c = CircuitIR(n)
    for _ in range(size):
        if rng.random() < 0.5:
            a, b = rng.choice(n, 2, replace=False)
            c.append(str(rng.choice(["CZ", "CNOT"])), [int(a), int(b)])
        else:
            c.append("Rx", [int(rng.integers(n))], [float(rng.uniform(0, 6))])
    return c


def test_moved_atoms_run_the_same_circuit_and_nothing_else():
    profile, rng = MoveProfile(2, 3, validated=True), np.random.default_rng(0)
    for _ in range(12):
        c = random_circuit(rng, 6, 25)
        steps = compile_moves(c, profile)
        run = check_moves(steps, 6, profile)
        a, b = c.statevector(), run.statevector()
        assert abs(np.vdot(a, b)) == pytest.approx(1)
        assert {i.name for i in run} <= {"Rx", "H", "CZ"}
    row = MoveProfile(2, 8, validated=True)
    c = CircuitIR(16)
    for q in range(8):
        c.append("CZ", [q, q + 8])
    pulses = [s for s in compile_moves(c, row) if s["do"] == "pulse"]
    assert len(pulses) == 1 and len(pulses[0]["pairs"]) == 8  # a whole row moves at once
    crossed = CircuitIR(16).append("CZ", [0, 9]).append("CZ", [1, 8])
    assert sum(s["do"] == "pulse" for s in compile_moves(crossed, row)) == 2  # beams must not cross


def test_illegal_moves_and_unknown_machines_are_refused():
    profile = MoveProfile(1, 4, validated=True)
    with pytest.raises(FeatureNotAvailableError, match="not been validated"):
        compile_moves(CircuitIR(2).append("CZ", [0, 1]), MoveProfile(1, 4))
    with pytest.raises(FeatureNotAvailableError, match="SWAP"):
        compile_moves(CircuitIR(2).append("SWAP", [0, 1]), profile)
    with pytest.raises(FeatureNotAvailableError, match="analog"):
        compile_moves(flat([(0, 0)], 1, 0, 1), profile)
    with pytest.raises(FeatureNotAvailableError, match="gate circuits"):
        AtomModel(CircuitIR(2).h(0))
    with pytest.raises(ResourceLimitExceeded):
        compile_moves(CircuitIR(5).append("CZ", [0, 4]), profile)
    with pytest.raises(ValidationError):
        MoveProfile(1, 4, spacing=4.0)
    steps = compile_moves(CircuitIR(4).append("CZ", [0, 1]).append("CZ", [2, 3]), profile)
    assert check_moves(steps, 4, profile).count_ops() == {"CZ": 2}
    wrong = [dict(s) for s in steps]
    wrong[1]["pairs"] = [(0, 1)]
    with pytest.raises(ValidationError, match="the pulse hits"):
        check_moves(wrong, 4, profile)
    with pytest.raises(ValidationError, match="did not return"):
        check_moves(steps[:-1], 4, profile)
    crossing = [{"do": "move", "moves": [{"qubit": 0, "from": profile.site(0), "to": (32.0, 0.0)}, {"qubit": 1, "from": profile.site(1), "to": (5.0, 0.0)}]}]
    with pytest.raises(ValidationError, match="made together"):
        check_moves(crossing, 4, profile)
