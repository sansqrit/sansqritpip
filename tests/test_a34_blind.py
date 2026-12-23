"""Computing by measurements and hidden computing: against circuits, over all secrets, and with servers that cheat."""
import math
from itertools import product

import numpy as np
import pytest

from sansqrit import blind_a34 as blind
from sansqrit.blind_a34 import (Client, Pattern, Server, cheating_chance, checked_run, colours, forgery_chance, hidden_run, open_seal, pattern_counts, random_clifford, seal, to_pattern)
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.synthesis_a22 import CliffordTableau, synthesize_clifford


def random_circuit(rng, n, gates):
    c = CircuitIR(n)
    for _ in range(gates):
        name = str(rng.choice(["H", "T", "Rx", "Ry", "Rz", "CNOT", "CZ", "SWAP", "RXX"]))
        two = name in ("CNOT", "CZ", "SWAP", "RXX") and n > 1
        if name in ("CNOT", "CZ", "SWAP", "RXX") and n == 1:
            continue
        c.append(name, rng.choice(n, 2 if two else 1, replace=False).tolist(), [float(rng.uniform(0, 6))] if name in ("Rx", "Ry", "Rz", "RXX") else [])
    return c


class Chosen(Server):
    """Returns prescribed results and keeps the chance of the whole row."""

    def __init__(self, bits):
        super().__init__()
        self.bits, self.chance = list(bits), 1.0

    def measure(self, node, angle):
        want = self.bits.pop(0)

        j = self.live.index(node)
        v = np.moveaxis(self.state.reshape((2,) * len(self.live)), j, 0).reshape(2, -1)
        w = np.exp(-1j * angle) * v[1]
        part = (v[0] - w if want else v[0] + w) / math.sqrt(2)
        p = float(np.sum(abs(part) ** 2))
        self.chance *= p
        self.state = part / math.sqrt(p) if p > 1e-15 else part
        self.live.pop(j)
        return want


def exact(pattern, seed=None):
    """Distribution of the answers from every row of measurement results."""
    out = np.zeros(1 << len(pattern.wires))
    for bits in product((0, 1), repeat=pattern.nodes):
        server = Chosen(bits)
        answer = hidden_run(pattern, server, seed=seed)
        out[sum(b << q for q, b in enumerate(answer))] += server.chance
    return out


def test_every_row_of_results_gives_the_circuit():
    rng = np.random.default_rng(0)
    for k in range(4):
        c = random_circuit(rng, 1, 6)
        p = to_pattern(c)
        assert p.nodes <= 4 and np.allclose(exact(p, seed=k), abs(c.statevector()) ** 2, atol=2e-4)
    c = CircuitIR(2)
    c.ry(0.7, 0).cx(0, 1).rx(1.1, 1)
    p = to_pattern(c)
    assert p.nodes <= 13 and np.allclose(exact(p, seed=5), abs(c.statevector()) ** 2, atol=2e-4)


def test_larger_circuits():
    """All results but the last ones are equally likely, so the chance of any row is known from the circuit."""
    rng = np.random.default_rng(1)
    for k in range(4):
        c = random_circuit(rng, 3, 14)
        p, want = to_pattern(c), abs(c.statevector()) ** 2
        for run in range(12):
            server = Chosen(rng.integers(2, size=p.nodes))
            answer = hidden_run(p, server, seed=run)
            assert server.chance * 2.0 ** (p.nodes - 3) == pytest.approx(want[sum(b << q for q, b in enumerate(answer))], abs=2e-3)
        r = p.report()
        assert r["nodes_at_once"] <= 4 and r["measurements"] == r["nodes"] == p.nodes


def test_counts():
    c = CircuitIR(2)
    c.ry(1.0, 0).cx(0, 1).x(1)
    p, one = to_pattern(c), math.sin(0.5) ** 2
    for hidden in (False, True):
        seen = pattern_counts(p, shots=600, hidden=hidden, seed=2)
        assert set(seen) == {"10", "01"} and seen["01"] / 600 == pytest.approx(one, abs=0.07)


def test_the_server_learns_nothing_but_the_graph():
    """All secrets are tried: the qubits and directions that the server sees do not depend on the angles."""
    grid, views = 4, []
    for angles in ((0.0, 0.0), (math.pi / 2, math.pi), (3 * math.pi / 2, math.pi / 2)):
        p = Pattern((("new", 0), ("new", 1), ("link", 0, 1), ("measure", 0, angles[0]), ("measure", 1, angles[1])), ((0, 1),))
        for told in product((0, 1), repeat=2):  # whatever the server answers
            view = np.zeros((grid, grid, 4, 4), complex)
            for theta in product(range(grid), repeat=2):
                for hide in product((0, 1), repeat=2):
                    c = Client(p, grid=grid, theta=theta, hide=hide)
                    v = np.kron(c.qubit(0), c.qubit(1))
                    d = c.direction(0, angles[0])
                    c.told(0, told[0])
                    e = c.direction(1, angles[1])
                    view[d, e] += np.outer(v, v.conj()) / (grid * 2) ** 2
            views.append(view)
    for v in views:
        assert np.allclose(v, np.eye(4)[None, None] / 4 / grid**2)
    # without the hiding bits the qubit and its direction together would tell the angle
    open_view = {}
    for angle in (0.0, math.pi / 2):
        v = np.zeros((grid, 2, 2), complex)
        for t in range(grid):
            c = Client(Pattern((("new", 0), ("measure", 0, angle)), ((0,),)), grid=grid, theta=[t], hide=[0])
            v[c.direction(0, angle)] += np.outer(c.qubit(0), c.qubit(0).conj()) / grid
        open_view[angle] = v
    assert not np.allclose(open_view[0.0], open_view[math.pi / 2])


def deterministic():
    c = CircuitIR(3)
    c.x(0).h(1).cz(0, 1).h(1).cx(1, 2)  # answer 111
    assert abs(c.statevector()[7]) == pytest.approx(1)
    return to_pattern(c)


def test_tests_find_every_false_result():
    p = deterministic()
    k = max(colours(p)) + 1
    assert all(colours(p)[a] != colours(p)[b] for a, b in p.links) and k <= 3
    assert all(blind.test_round(p, Server(seed=s), seed=s) for s in range(60))
    for node in range(p.nodes):
        failed = sum(not blind.test_round(p, Server(flip=[node], seed=s), seed=s) for s in range(150)) / 150
        assert failed >= 1 / k - 0.12
    # chances of errors, not only fixed ones
    assert 0.2 < sum(not blind.test_round(p, Server(noise=0.1, seed=s), seed=s) for s in range(200)) / 200 < 0.9


def test_checked_answers():
    p = deterministic()
    good = checked_run(p, Server(seed=1), computations=9, tests=9)
    assert good["accepted"] and good["answer"] == "111" and good["qubits_sent"] == 18 * p.nodes
    last = [w[-1] for w in p.wires]
    bad = checked_run(p, Server(flip=last[:1], seed=2), computations=9, tests=15, seed=2)
    assert not bad["accepted"] and bad["answer"] is None and bad["failed_tests"] >= 1
    noisy = checked_run(p, Server(noise=0.01, seed=3), computations=15, tests=15, allowed=5, seed=3)
    assert noisy["accepted"] and noisy["answer"] == "111"


def test_the_chance_of_cheating():
    # by drawing: attack the best number of rounds
    d, t, w, k = 5, 5, 0, 2
    rng, best = np.random.default_rng(4), 0
    kinds = np.array([True] * d + [False] * t)
    for attacked in range(3, 11):
        wins = 0
        for _ in range(4000):
            hit = rng.permutation(kinds)[:attacked]
            wins += hit.sum() >= 3 and (rng.random((~hit).sum()) < 1 / k).sum() <= w
        best = max(best, wins / 4000)
    assert cheating_chance(d, t, w, k) == pytest.approx(best, abs=0.025)
    values = [cheating_chance(n, n, 0, 3) for n in (5, 21, 81)]
    assert values[0] > values[1] > values[2] and values[2] < 1e-4


# ------------------------------------------------------------------ protected messages
def symplectic(t):
    m = np.hstack([t.x, t.z]).astype(int)
    n = t.n
    form = np.block([[np.zeros((n, n), int), np.eye(n, dtype=int)], [np.eye(n, dtype=int), np.zeros((n, n), int)]])
    return (m @ form @ m.T % 2 == form).all()


def test_random_clifford_operations():
    assert all(symplectic(random_clifford(n, seed)) for n in (1, 2, 5) for seed in range(10))
    # one qubit: all 24 operations, equally often
    seen = {}
    for s in range(4800):
        t = random_clifford(1, s)
        key = (*t.x.ravel().tolist(), *t.z.ravel().tolist(), *t.sign.tolist())
        seen[key] = seen.get(key, 0) + 1
    assert len(seen) == 24 and max(seen.values()) < 270 and min(seen.values()) > 135
    # two qubits: the image of a fixed Pauli is equally likely to be each of the 15 others
    images = np.zeros(16)
    for s in range(6000):
        t = random_clifford(2, s)
        images[t.x[0] @ [1, 2] + t.z[0] @ [4, 8]] += 1
    assert images[0] == 0 and abs(images[1:] / 6000 - 1 / 15).max() < 0.015
    t = random_clifford(4, 7)
    assert CliffordTableau.from_circuit(synthesize_clifford(t)[0]) == t


def test_sealed_messages():
    rng = np.random.default_rng(5)
    m = rng.normal(size=2) + 1j * rng.normal(size=2)
    m /= np.linalg.norm(m)
    got, p = open_seal(seal(m, 3, key=11), 3, key=11)
    assert p == pytest.approx(1) and abs(np.vdot(m, got)) == pytest.approx(1)
    # without the key nothing can be seen: the mean over keys is the fully mixed state
    rho = sum(np.outer(v, v.conj()) for v in (seal(m, 1, key=k) for k in range(3000))) / 3000
    assert np.linalg.norm(rho - np.eye(4) / 4) < 0.05
    accepted = changed = 0
    keys = 1500
    for k in range(keys):
        v = seal(m, 2, key=k)
        v = v[np.arange(8) ^ 1]  # an attacker flips one qubit
        got, p = open_seal(v, 2, key=k)
        assert min(p, abs(1 - p)) < 1e-9
        if p > 0.5:
            accepted += 1
            changed += abs(np.vdot(m, got)) < 1 - 1e-9
    f = forgery_chance(1, 2)
    assert accepted / keys == pytest.approx(f["accepted"], abs=0.035) and changed / keys == pytest.approx(f["accepted_and_changed"], abs=0.035)
    assert all(forgery_chance(1, d)["accepted_and_changed"] <= 2.0**-d for d in range(1, 20))


def test_wrong_input_is_refused():
    c, m = CircuitIR(3), CircuitIR(1, 1)
    c.ccx(0, 1, 2)
    m.measure(0, 0)
    p = deterministic()
    for f in (lambda: to_pattern(c), lambda: to_pattern(m), lambda: Server(noise=2), lambda: Client(p, grid=6), lambda: checked_run(p, Server(), tests=0), lambda: seal([1, 0, 0], 1, key=0), lambda: seal([1, 1], 1, key=0), lambda: open_seal(np.eye(4)[0], 2, key=0)):
        with pytest.raises(ValidationError):
            f()
    with pytest.raises(ResourceLimitExceeded):
        hidden_run(p, Server(max_live=2))
