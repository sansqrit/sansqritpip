"""AR-200: Hoare logic for programs with measurements, branches and loops."""
import numpy as np
import pytest

from sansqrit.controlflow_a23 import Program, bit, interpret, register_equals
from sansqrit.errors import ResourceLimitExceeded, UnboundParameterError, ValidationError
from sansqrit.hoare_a40 import Assertion as A
from sansqrit.hoare_a40 import expected_cost, same_effect, verify_triple, weakest_precondition
from sansqrit.quantum import CircuitIR, Parameter


def random_vector(rng, n):
    v = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    return v / np.linalg.norm(v)


def teleport(bug=False):
    p = Program(3, 2)
    p.cx(0, 1)
    p.h(0)
    p.measure(0, 0)
    p.measure(1, 1)
    with p.if_(bit(1)):
        p.x(2)
    if not bug:
        with p.if_(bit(0)):
            p.z(2)
    return p


def test_teleportation_and_a_broken_one():
    v = random_vector(np.random.default_rng(1), 1)
    before = A.vector(3, 2, v, [0]) & A.stabilizer(3, 2, ["X1 X2", "Z1 Z2"])
    after = A.vector(3, 2, v, [2])
    good = verify_triple(before, teleport(), after)
    assert good and good.check_outline()
    bad = verify_triple(before, teleport(True), after)
    assert not bad
    assert abs(bad.witness["reached"] - bad.witness["promised"] - bad.margin) < 1e-9
    assert not same_effect(teleport(), teleport(True))
    assert same_effect(teleport(), teleport())


def random_program(rng):
    p = Program(2, 2)

    def fill(count, depth):
        for _ in range(count):
            x = int(rng.integers(9))
            a, b = map(int, rng.permutation(2))
            if x == 0:
                p.h(a)
            elif x == 1:
                p.rx(float(rng.uniform(0, 3)), a)
            elif x == 2:
                p.cx(a, b)
            elif x == 3:
                p.t(a)
            elif x == 4:
                p.measure(a, b)
            elif x == 5:
                p.reset(a)
            elif x == 6 and depth < 2:
                with p.if_(bit(a)):
                    fill(2, depth + 1)
                if rng.random() < 0.5:
                    with p.else_():
                        fill(2, depth + 1)
            elif x == 7 and depth < 2:
                with p.while_(bit(a) if rng.random() < 0.5 else ~register_equals([0, 1], 2), max_iterations=int(rng.integers(1, 5))):
                    p.h(b)
                    p.measure(b, a)
                    fill(1, depth + 1)
            elif x == 8 and depth < 2:
                with p.for_([0.1, 0.7, 1.3]) as angle:
                    p.ry(angle, a)
                    fill(1, depth + 1)
            else:
                p.ry(0.3, a)

    fill(int(rng.integers(2, 7)), 0)
    return p


def test_weakest_preconditions_agree_with_the_interpreter():
    rng = np.random.default_rng(2)
    for _ in range(40):
        p = random_program(rng)
        parts = {}
        for bits in np.ndindex(2, 2):
            g = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
            h = g @ g.conj().T
            parts[bits] = h / np.linalg.norm(h, 2)
        post, v = A(2, 2, parts), random_vector(rng, 2)
        for partial in (False, True):
            run = interpret(p, initial=v)
            direct = sum(post.value(m, b) for b, m in run.finished.items()) + (run.unfinished_probability if partial else 0)
            weakest = weakest_precondition(p, post, partial=partial)
            assert abs(weakest.value(v, (0, 0)) - direct) < 1e-8


def repeat_until_success(passes):
    p = Program(2, 1)
    p.h(1)
    p.measure(1, 0)
    with p.while_(bit(0), max_iterations=passes):
        p.reset(1)
        p.h(1)
        p.measure(1, 0)
    return p


def test_loops_and_invariants():
    done = A.stabilizer(2, 1, ["Z1"]).when(bit(0, 0))
    assert not verify_triple(A.true(2, 1), repeat_until_success(3), done)  # a run may be stopped by the bound
    assert verify_triple(A.true(2, 1), repeat_until_success(60), done)
    invariant = A.true(2, 1).when(bit(0)) | done
    r = verify_triple(A.true(2, 1), repeat_until_success(5), done, partial=True, invariants={0: invariant})
    assert r and r.check_outline()
    assert not verify_triple(A.true(2, 1), repeat_until_success(5), done, partial=True, invariants={0: A.true(2, 1)})
    assert 1.0 < expected_cost(repeat_until_success(200), weights={"measure": 1}) < 2.1


def test_bit_flip_code():
    c = Program(5, 2)
    for a, b in ((0, 3), (1, 3), (1, 4), (2, 4)):
        c.cx(a, b)
    c.measure(3, 0)
    c.measure(4, 1)
    for syndrome, q in ((1, 0), (3, 1), (2, 2)):
        with c.if_(register_equals([0, 1], syndrome)):
            c.x(q)
    v = random_vector(np.random.default_rng(3), 1)
    code = np.zeros(8, complex)
    code[0], code[7] = v
    ready = A.stabilizer(5, 2, ["Z3", "Z4"])
    after = A.vector(5, 2, code, [0, 1, 2])
    for flipped in (0, 1, 2, 4):  # nothing or one flip is repaired
        assert verify_triple(A.vector(5, 2, code[np.arange(8) ^ flipped], [0, 1, 2]) & ready, c, after)
    assert not verify_triple(A.vector(5, 2, code[np.arange(8) ^ 3], [0, 1, 2]) & ready, c, after)


def test_plain_circuits():
    bell = CircuitIR(2).h(0).cx(0, 1)
    assert verify_triple(A.stabilizer(2, 0, ["Z0", "Z1"]), bell, A.stabilizer(2, 0, ["X0 X1", "Z0 Z1"]))
    assert not verify_triple(A.stabilizer(2, 0, ["Z0"]), bell, A.stabilizer(2, 0, ["X0 X1", "Z0 Z1"]))


@pytest.mark.parametrize("call, error", [
    (lambda: A.true(7), ResourceLimitExceeded),
    (lambda: A.true(1, 9), ResourceLimitExceeded),
    (lambda: A.matrix(1, 0, 2 * np.eye(2)), ValidationError),
    (lambda: A.matrix(1, 0, np.eye(4)), ValidationError),
    (lambda: A.vector(1, 0, [1, 1]), ValidationError),
    (lambda: A.stabilizer(1, 0, ["X0", "Z0"]), ValidationError),
    (lambda: A.stabilizer(1, 0, ["Q0"]), ValidationError),
    (lambda: A.true(1) & A.true(2), ValidationError),
    (lambda: weakest_precondition(3, A.true(1)), ValidationError),
    (lambda: weakest_precondition(CircuitIR(2), A.true(1)), ValidationError),
    (lambda: weakest_precondition(CircuitIR(1).rx(Parameter("a"), 0), A.true(1)), UnboundParameterError),
    (lambda: weakest_precondition(repeat_until_success(2), A.true(2, 1), invariants={0: A.true(2, 1)}), (ValidationError, TypeError)),
    (lambda: verify_triple(A.true(2, 1), repeat_until_success(2), A.true(2, 1), invariants={0: A.true(2, 1)}), ValidationError),
    (lambda: verify_triple(A.true(2, 1), repeat_until_success(2), A.true(2, 1), partial=True, invariants={5: A.true(2, 1)}), ValidationError),
    (lambda: same_effect(CircuitIR(1), CircuitIR(2)), ValidationError),
    (lambda: expected_cost(CircuitIR(1), weights={"x": -1}), ValidationError),
    (lambda: expected_cost(CircuitIR(1), state=[1, 1]), ValidationError),
])
def test_wrong_inputs_and_limits(call, error):
    with pytest.raises(error):
        call()


def test_same_effect_is_false_as_a_condition():
    result = same_effect(teleport(), teleport(True))
    assert bool(result) is False and result.same is False and result.difference > 0.01
