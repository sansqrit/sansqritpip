"""Pauli frames, measurement-aware simplification, uncomputation and pebbling, all checked exactly."""
import itertools
import math

import numpy as np
import pytest

import sansqrit as sq
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.frames_a24 import _distribution, simplify_for_measurement, track_pauli_frame
from sansqrit.reversible_a24 import Logic, compile_logic


def teleport(angle=0.7):
    c = sq.CircuitIR(3, 3).ry(angle, 0).h(1).cx(1, 2).cx(0, 1).h(0).measure([0, 1], [0, 1])
    return c.x(2, condition=(1, 1)).z(2, condition=(0, 1))


def random_dynamic(seed, clifford=True):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 4))
    c = sq.CircuitIR(n, 3)
    measured = 0
    for _ in range(16):
        a, b = (int(x) for x in rng.permutation(n)[:2])
        k = int(rng.integers(12 if clifford else 14))
        name = "XYZ"[int(rng.integers(3))]
        if k < 3:
            c.append(name, [a])
        elif k < 5:
            c.append(name, [a], condition=(int(rng.integers(3)), int(rng.integers(2))))
        elif k == 5 and measured < 5:
            c.measure(a, int(rng.integers(3))); measured += 1
        elif k == 6:
            c.reset(a)
        elif k < 12:
            [lambda: c.h(a), lambda: c.s(a), lambda: c.cx(a, b), lambda: c.append("ECR", [a, b]), lambda: c.append("iSWAP", [a, b])][k - 7]()
        else:
            c.t(a) if k == 12 else c.ry(0.6, a)
    return c.measure(list(range(n)), list(range(n)))


def test_teleportation_needs_no_waiting():
    c = teleport().measure(2, 2)
    r = track_pauli_frame(c)
    assert r.verify() and r.report["operations_waiting_for_a_measurement"] == [2, 0] and r.report["pauli_gates_removed"] == 2 and r.outputs[2] == (0, (1, 2))
    p = sum(v for k, v in _distribution(c).items() if k[0] == "1")
    assert p == pytest.approx(math.sin(0.35) ** 2)
    assert track_pauli_frame(teleport()).final_frame[2] == ((0, (1,)), (0, (0,)))  # still due on the quantum output


@pytest.mark.parametrize("clifford", [True, False])
def test_random_dynamic_circuits_keep_their_outcomes(clifford):
    removed = applied = 0
    for seed in range(60):
        r = track_pauli_frame(random_dynamic(seed, clifford))
        assert r.verify(), seed
        removed += r.report["pauli_gates_removed"]; applied += r.report["pauli_gates_applied"]
        if clifford:
            assert not any(i.name in {"X", "Y", "Z"} for i in r.circuit)
    assert removed > 100 and (applied == 0) == clifford


def test_frame_errors_and_a_wrong_decoder():
    r = track_pauli_frame(teleport().measure(2, 2))
    object.__setattr__(r, "outputs", (*r.outputs[:2], (0, (2,))))
    assert not r.verify()
    with pytest.raises(ValidationError):
        track_pauli_frame(sq.CircuitIR(1).x(0))
    with pytest.raises(ValidationError):
        r.decode("01")
    c = teleport().measure(2, 2)
    c.append("H", [0], condition=(2, 1))
    with pytest.raises(FeatureNotAvailableError, match="recorded bits"):
        track_pauli_frame(c)


def test_operations_no_measurement_notices():
    c = sq.CircuitIR(3, 1).h(0).cx(0, 1).rz(0.3, 0).cz(0, 2).h(2).measure(0, 0).h(0)
    out, r = simplify_for_measurement(c, outputs="bits")
    assert [i.name for i in out] == ["H", "measure"] and r["verified"] is True and r["gates"] == [6, 1] and r["removed"] == [1, 2, 3, 4, 6]
    kept, r = simplify_for_measurement(c, outputs="state")
    assert kept.to_dict() == c.to_dict() and "output" in r["reason"]
    with pytest.raises(TypeError):
        simplify_for_measurement(c)  # the caller has to say what is used
    with pytest.raises(ValidationError):
        simplify_for_measurement(sq.CircuitIR(1).h(0), outputs="bits")


def test_random_simplification_keeps_outcomes_and_conditions():
    dropped = 0
    for seed in range(60):
        c = random_dynamic(seed, False)
        c.instructions.pop()  # measure one qubit only at the end, so that something is unused
        c.measure(0, 0)
        out, r = simplify_for_measurement(c, outputs="bits", verify=True)
        dropped += len(r["removed"])
        again, _ = simplify_for_measurement(out, outputs="bits", verify=False)
        assert len(again) == len(out)
    assert dropped > 60


def adder(n):
    """Sum bits and carry of two n-bit numbers."""
    f = Logic(2 * n)
    carry = None
    for k in range(n):
        a, b = f.inputs[k], f.inputs[n + k]
        half = f.xor(a, b)
        f.output(half if carry is None else f.xor(half, carry))
        carry = f.and_(a, b) if carry is None else f.xor(f.and_(a, b), f.and_(half, carry))
    f.output(carry)
    return f


def chain(n):
    f = Logic(n + 1)
    v = f.inputs[0]
    for k in range(n):
        v = f.and_(v, f.inputs[k + 1])
    f.output(v)
    return f


@pytest.mark.parametrize("strategy", ["bennett", "eager", "pebble", "auto"])
def test_an_adder_adds_and_leaves_no_garbage(strategy):
    p = compile_logic(adder(3), strategy=strategy)
    v = p.verify()
    assert v == {"correct": True, "exhaustive": True, "cases": 1 << 10}
    a, b = 5, 7
    bits = [a >> k & 1 for k in range(3)] + [b >> k & 1 for k in range(3)]
    assert sum(int(x[0]) << k for k, x in enumerate(adder(3).evaluate([[x] for x in bits]))) == a + b


def test_verification_notices_garbage_and_wrong_outputs():
    p = compile_logic(adder(2))
    p.circuit.cx(0, p.ancilla_wires[0])
    assert not p.verify()["correct"]
    q = compile_logic(adder(2))
    q.circuit.x(q.output_wires[0])
    assert not q.verify()["correct"]


def test_fewer_ancillas_cost_more_steps():
    """A chain of n values needs fewer ancillas if values are computed again; with free space each is computed and cleared once."""
    f = chain(7)
    rows = {}
    for space in range(1, 8):
        try:
            p = compile_logic(f, strategy="pebble", max_ancillas=space)
        except ResourceLimitExceeded:
            continue
        assert p.verify()["correct"] and p.report["ancillas"] <= space
        rows[space] = p.report["toffoli"]
    assert min(rows) == 3 and rows[7] == 14
    assert [rows[k] for k in sorted(rows)] == sorted(rows.values(), reverse=True) and rows[3] > rows[7]


@pytest.mark.parametrize("pebbles", [1, 2, 3])
def test_known_reach_of_reversible_pebbling(pebbles):
    """With s pebbles a chain of length 2^s - 1 can be finished, and no longer one."""
    longest = 2 ** pebbles - 1
    assert compile_logic(chain(longest), strategy="pebble", max_ancillas=pebbles).verify()["correct"]
    with pytest.raises(ResourceLimitExceeded):
        compile_logic(chain(longest + 1), strategy="pebble", max_ancillas=pebbles)


def test_search_agrees_with_brute_force():
    """Fewest steps by trying every sequence, for a small network."""
    f = Logic(2)
    a = f.and_(*f.inputs)
    b = f.not_(a)
    f.output(f.xor(a, b))
    best = len(compile_logic(f, strategy="pebble").steps)
    need = {0: [], 1: [0], 2: [0, 1]}

    def reaches(moves):
        s, copied = set(), False
        for m in moves:
            if m == 3:
                if copied or 2 not in s:
                    return False
                copied = True
            elif all(c in s for c in need[m]):
                s ^= {m}
            else:
                return False
        return copied and not s
    assert best == 7 and not any(reaches(m) for k in range(1, best) for m in itertools.product(range(4), repeat=k))


def test_wires_are_used_again():
    f = Logic(6)
    for k in range(0, 6, 2):
        f.output(f.not_(f.and_(k, k + 1)))
    p = compile_logic(f, strategy="eager")
    assert p.report["ancillas"] == 2 and p.report["stored_values"] == 6 and p.verify()["correct"]


def test_large_networks_and_limits():
    f = adder(12)
    p = compile_logic(f)
    v = p.verify(samples=2000)
    assert v["correct"] and not v["exhaustive"] and "pebble" not in p.report["compared"]
    with pytest.raises(ResourceLimitExceeded):
        compile_logic(f, strategy="pebble")
    with pytest.raises(ResourceLimitExceeded, match="no order"):
        compile_logic(chain(5), max_ancillas=1)
    g = Logic(2)
    for bad in (lambda: g.and_(0, 0), lambda: g.and_(0, 9), lambda: g.xor(0), lambda: compile_logic(g), lambda: Logic(0)):
        with pytest.raises(ValidationError):
            bad()


def test_the_circuit_as_a_unitary():
    f = Logic(2)
    f.output(f.or_(*f.inputs))
    p = compile_logic(f, strategy="eager")
    u = p.circuit.unitary_matrix()
    for x in range(8):
        a, b, y = x & 1, x >> 1 & 1, x >> 2
        assert abs(u[a | b << 1 | (y ^ (a | b)) << 2, x]) == pytest.approx(1)
