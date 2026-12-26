"""Circuits over several machines: against the original circuit, every choice of loans, every order of pairs, and propagated errors."""
import math
from itertools import product

import numpy as np
import pytest

from sansqrit.compiler_a7 import instrument
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.links_a34 import Link, Memory, werner
from sansqrit.qec_a22 import UnionFindDecoder, corrects_all, rotated_surface
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.simulator import apply_matrix, instruction_matrix
from sansqrit.remote_a34 import Times, compare_split, distribute, place, run_split, schedule, seam_model, seam_study


def random_circuit(rng, n, gates, names=("CNOT", "CZ", "CP", "H", "T", "Rz", "Ry", "SWAP", "RZZ")):
    c = CircuitIR(n)
    for _ in range(gates):
        name = str(rng.choice(names))
        two = name in ("CNOT", "CZ", "CP", "SWAP", "RZZ", "RXX", "iSWAP")
        q = rng.choice(n, 2 if two else 1, replace=False).tolist()
        c.append(name, q, [float(rng.uniform(0, 6))] if name in ("CP", "Rz", "Ry", "RZZ", "RXX") else [])
    return c


def only_pairs_cross(split):
    crossing = [x for x in split.circuit if len({split.machine[q] for q in x.qubits}) > 1]
    return all(x.label == "pair" and x.name == "CNOT" for x in crossing) and len(crossing) == split.pairs


def test_one_remote_gate_is_exact_in_every_branch():
    for name, angles in (("CNOT", []), ("CZ", []), ("CP", [0.7])):
        c = CircuitIR(2)
        c.append(name, [0, 1], angles)
        s = distribute(c, [0, 1])
        assert s.pairs == 1 and only_pairs_cross(s) and s.report()["classical_bits"] == 2
        branches = instrument(s.circuit)
        assert len(branches) == 4
        u = c.unitary_matrix()
        for j in branches.values():
            j = np.asarray(j)
            # helpers start in |00>: the first four input columns; output index runs fastest
            block = j[:64, :64].reshape(4, 16, 4, 16)  # input, output
            data = np.einsum("aijbik->ajbk", block.reshape(4, 4, 4, 4, 4, 4))
            want = np.einsum("ja,kb->ajbk", u, u.conj())
            assert np.allclose(data, want / 4, atol=1e-10)


def test_split_circuits_equal_the_original():
    rng = np.random.default_rng(0)
    for k in range(10):
        n, machines = int(rng.integers(3, 6)), 2 + k % 2
        c = random_circuit(rng, n, 14, names=("CNOT", "CZ", "CP", "H", "T", "Rz", "SWAP", "RXX", "iSWAP", "RZZ"))
        where = [q % machines for q in rng.permutation(n)]
        s = distribute(c, where)
        assert only_pairs_cross(s) and s.pairs > 0
        assert compare_split(c, s, runs=4, seed=k)["lowest"] == pytest.approx(1, abs=1e-9)
    c = CircuitIR(3, 2)  # measurements and conditions stay where they are
    c.h(0).cx(0, 2).measure(0, 0).x(1, condition=(0, 1)).cx(1, 2).measure(2, 1)
    s = distribute(c, [0, 0, 1])
    v = np.eye(8)[0]
    for seed in range(8):
        out = run_split(s, v, seed=seed)
        assert abs(out[0b000]) == pytest.approx(1) or abs(out[0b011]) == pytest.approx(1)


def test_the_number_of_loans_is_the_smallest():
    from sansqrit.remote_a34 import _gates, _spread
    rng, packed = np.random.default_rng(1), 0
    for _ in range(25):
        c = random_circuit(rng, 4, 11, names=("CNOT", "CZ", "CP", "CZ", "H", "T"))
        where = (0, 0, 1, 1)
        gates, stretch, need = _spread(_gates(c), where), [0] * 4, []
        for g in gates:
            q = g.ins.qubits
            if len(q) == 2 and where[q[0]] != where[q[1]]:
                need.append([(q[j], stretch[q[j]]) for j in range(2) if g.reads[j]])
            for x, r in zip(q, g.reads):
                stretch[x] += not r
        nodes = sorted({x for a in need for x in a})
        best = min((sum(pick) for pick in product((0, 1), repeat=len(nodes)) if all(any(pick[nodes.index(x)] for x in a) for a in need)), default=0)
        s = distribute(c, where)
        assert s.pairs == best
        packed += len(need) - best
    assert packed > 20
    c = CircuitIR(4)  # one control for three targets: a single pair
    c.cx(0, 1).cx(0, 2).t(0).cx(0, 3)
    assert distribute(c, [0, 1, 1, 1]).pairs == 1
    c.h(0).cx(0, 1)
    assert distribute(c, [0, 1, 1, 1]).pairs == 2


def test_placement():
    c = CircuitIR(6)  # two groups that are mixed in the numbering
    for a, b in ((0, 2), (2, 4), (0, 4), (1, 3), (3, 5), (1, 5)):
        c.h(a).cx(a, b)
    c.cz(0, 1)
    r = place(c, [3, 3])
    assert r["proven"] and r["pairs"] == 1 and r["in_order"] > 3 and {r["where"][q] for q in (0, 2, 4)} != {r["where"][q] for q in (1, 3, 5)}
    found = place(c, [3, 3], exact_limit=0)
    assert not found["proven"] and found["pairs"] == 1
    rng = np.random.default_rng(2)
    hits = 0
    for k in range(6):
        c = random_circuit(rng, 7, 16, names=("CNOT", "CZ", "H", "T"))
        exact, near = place(c, [4, 4]), place(c, [4, 4], exact_limit=0, seed=k)
        assert distribute(c, near["where"]).pairs == near["pairs"] >= exact["pairs"] and max(near["where"].count(m) for m in (0, 1)) <= 4
        hits += near["pairs"] == exact["pairs"]
    assert hits >= 4


def test_errors_of_pairs():
    c = CircuitIR(2)
    c.cx(0, 1)
    s = distribute(c, [0, 1])
    pair = np.array([0.8, 0.09, 0.07, 0.04])
    # process fidelity from a maximally entangled input: the error of the pair must be seen, whatever it is
    for e in range(4):
        got = compare_split(c, s, pair=np.eye(4)[e], runs=300, seed=3)["mean"]
        assert got == pytest.approx(1) if e == 0 else abs(got - 0.2) < 0.05  # average fidelity of a wrong Pauli is 1/(d+1)
    r = compare_split(c, s, pair=pair, runs=3000, seed=4)
    assert abs(r["mean"] - (0.8 + 0.2 / 5)) < 4 * r["error"] and r["at_least"] == pytest.approx(0.8)
    c = random_circuit(np.random.default_rng(5), 4, 24)
    s = distribute(c, [0, 1, 0, 1])
    r = compare_split(c, s, pair=werner(0.97), runs=400, seed=5)
    assert s.pairs > 2 and r["mean"] + 4 * r["error"] > r["at_least"] == pytest.approx(0.97**s.pairs)


# ------------------------------------------------------------------ time
def valid(split, r, link, times, buffer):
    """Independent check of a schedule with equal times per pair."""
    steps, start, end = r["steps"], r["start"], r["end"]
    per = link.attempt_time / link.chance
    for q in range(split.circuit.n_qubits):
        mine = [k for k, x in enumerate(steps) if q in x.qubits]
        assert all(end[a] <= start[b] + 1e-9 for a, b in zip(mine, mine[1:]))
    for k, x in enumerate(steps):
        if x.condition:
            j = max(i for i in range(k) if x.condition[0] in steps[i].clbits)
            assert end[j] + times.message * (split.machine[steps[j].qubits[0]] != split.machine[x.qubits[0]]) <= start[k] + 1e-9
    for key in {tuple(sorted(split.machine[q] for q in x.qubits)) for x in steps if x.label == "pair" and x.name == "CNOT"}:
        taken = sorted(start[k] for k, x in enumerate(steps) if x.label == "pair" and x.name == "CNOT" and tuple(sorted(split.machine[q] for q in x.qubits)) == key)
        finished = 0.0
        for j, t in enumerate(taken):
            finished = max(finished, taken[j - buffer] if j >= buffer else 0.0) + per
            assert t >= finished - 1e-9


def test_schedules_are_valid_and_compared_with_every_order():
    rng, times, better, equal = np.random.default_rng(6), Times(message=3.0), 0, 0
    for k in range(12):
        c = random_circuit(rng, 6, 14, names=("CNOT", "CZ", "H", "T", "CNOT"))
        s = distribute(c, [0, 0, 0, 1, 1, 1], reuse=k % 4 == 3)
        assert k % 4 == 3 or s.circuit.n_qubits == 6 + 2 * s.pairs
        link = Link(0.05)
        for buffer in (1, 3):
            a, b = (schedule(s, link, times=times, buffer=buffer, order=o) for o in ("longest", "program"))
            for r in (a, b):
                valid(s, r, link, times, buffer)
                assert r["time"] >= max(r["without_waiting_for_pairs"], 20 * s.pairs) - 1e-9
            better += a["time"] < b["time"] - 1e-9
            equal += a["time"] <= b["time"] + 1e-9
    assert better >= 2 and equal >= 20
    quick = schedule(s, Link(1.0, 1e-9), times=times)
    assert quick["time"] == pytest.approx(quick["without_waiting_for_pairs"], abs=1e-6)


def test_the_longest_work_first():
    # two loans wait for one link; the second one has much more work after it
    c = CircuitIR(4)
    c.cx(0, 2).cx(1, 3)
    for _ in range(100):
        c.h(3).t(3)
    s, link = distribute(c, [0, 0, 1, 1], reuse=False), Link(0.01)
    a, b = schedule(s, link), schedule(s, link, order="program")
    assert a["time"] == pytest.approx(b["time"] - 100)  # the long part starts one pair earlier
    kept = schedule(s, Link(0.01, pair=tuple(werner(0.98))), memory=Memory(1e4, 5e3), buffer=2)
    assert 0.9 < kept["fidelity_at_least"] <= 0.98**2 + 1e-12
    drawn = [schedule(s, link, seed=k)["time"] for k in range(400)]
    assert np.std(drawn) > 10 and np.mean(drawn) == pytest.approx(a["time"], rel=0.15)
    late = CircuitIR(4)
    for _ in range(100):
        late.h(1)
    late.cx(1, 3)
    r = schedule(distribute(late, [0, 0, 1, 1]), Link(0.5, pair=tuple(werner(0.98))), memory=Memory(100.0, 100.0))
    assert r["mean_wait_of_pairs"] == pytest.approx(98) and r["fidelity_at_least"] < 0.6


# ------------------------------------------------------------------ error correction
@pytest.mark.parametrize("kind", ["X", "Z"])
def test_errors_of_a_pair_in_a_check(kind):
    """A check of four qubits, two on each machine, with every error of its pair."""
    gate = {"X": "CNOT", "Z": "CZ"}[kind]
    c = CircuitIR(5)  # qubit 4 is the helper that reads the check
    c.h(4)
    for q in range(4):
        c.append(gate, [4, q])
    c.h(4)
    s = distribute(c, [0, 0, 1, 1, 0])
    assert s.pairs == 1
    rng = np.random.default_rng(7)
    v = rng.normal(size=16) + 1j * rng.normal(size=16)  # any state in the +1 space of the check
    m = {"X": np.array([[0, 1], [1, 0]]), "Z": np.diag([1, -1])}[kind]
    full = v
    for q in range(4):
        full = apply_matrix(full, 4, m.astype(complex), (q,))
    v = (v + full) / np.linalg.norm(v + full)
    far = apply_matrix(apply_matrix(v, 4, m.astype(complex), (2,)), 4, m.astype(complex), (3,))
    for e, (flipped, data) in enumerate([(0, v), (0, far), (1, v), (1, far)]):  # none, X, Z, Y
        for seed in range(4):
            out = run_split(s, np.concatenate([v, 0 * v]), pair=np.eye(4)[e], seed=seed)
            assert abs(np.vdot(np.concatenate([0 * data, data] if flipped else [data, 0 * data]), out)) == pytest.approx(1)


def test_a_code_over_two_machines():
    perfect = [1, 0, 0, 0]
    for kind in "XZ":
        one, two = seam_model(3, 2, 0.01, 0.01, perfect, errors=kind), seam_model(3, 2, 0.01, 0.01, werner(0.9), errors=kind)
        assert [a.shape for a in one.arrays()][0][0] == two.arrays()[0].shape[0] and len(two.faults) > 0
        assert corrects_all(one, UnionFindDecoder(one), 1)
        # one wrong pair puts two errors on neighbouring qubits; along the cut they lie on a logical line of Z, not of X
        assert corrects_all(two, UnionFindDecoder(two), 1) == (kind == "X")
    rows = seam_study((3, 5), (1.0, 0.98, 0.7), shots=1500, data_error=0.02, read_error=0.02)
    by = {(r["distance"], r["pair_fidelity"]): r for r in rows}
    rate = {k: r["X"]["logical_error_rate"] + r["Z"]["logical_error_rate"] for k, r in by.items()}
    assert rate[5, 1.0] < rate[3, 1.0] and rate[5, 0.98] < rate[3, 0.98] and rate[5, 0.7] > 2 * rate[5, 1.0] and by[5, 0.7]["Z"]["logical_error_rate"] > 3 * by[5, 0.7]["X"]["logical_error_rate"]
    assert all(r["pairs_per_round"] == r["distance"] for r in rows)
    # far fewer pairs than checks, and a slow link makes the round longer
    slow = seam_study((3,), (0.9,), link=Link(0.01), shots=10)[0]
    assert slow["round_time"] > 100 > slow["round_time_one_machine"] and slow["pairs_per_round"] < len(rotated_surface(3).hx) + len(rotated_surface(3).hz)


def test_wrong_input_is_refused():
    c = CircuitIR(3)
    c.ccx(0, 1, 2)
    d = CircuitIR(2, 1)
    d.cx(0, 1)
    s = distribute(d, [0, 1])
    m = CircuitIR(2, 1)
    m.measure(0, 0)
    for f in (lambda: distribute(c, [0, 1, 1]), lambda: distribute(d, [0]), lambda: place(d, [1]), lambda: run_split(s, [1, 1, 0, 0]), lambda: compare_split(m, distribute(m, [0, 1])), lambda: schedule(s, Link(0.5), buffer=0),
              lambda: schedule(s, {(0, 2): Link(0.5)}), lambda: seam_model(3, 1, 0.01, 0.01, [1, 0, 0, 0], errors="Y")):
        with pytest.raises(ValidationError):
            f()
    big = CircuitIR(20)
    big.cx(0, 19)
    with pytest.raises(ResourceLimitExceeded):
        run_split(distribute(big, [0] * 10 + [1] * 10), np.eye(1, 1 << 20)[0])
    assert distribute(c, [1, 1, 1]).pairs == 0
