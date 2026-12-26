"""AR-197: equality by satisfiability, with proofs that are checked by other code."""
from dataclasses import replace

import numpy as np
import pytest
from a40_circuits import cuccaro, increments

from sansqrit.errors import FeatureNotAvailableError, ValidationError
from sansqrit.quantum import CircuitIR, Parameter
from sansqrit.quantum.simulator import circuit_unitary
from sansqrit.smt_a40 import check_steps, run_smtlib, smt_equal, to_dimacs, to_smtlib


def random_classical(rng, n, depth):
    c = CircuitIR(n)
    for _ in range(depth):
        q = [int(x) for x in rng.permutation(n)]
        k = int(rng.integers(9))
        if k == 0:
            c.x(q[0])
        elif k == 1 and n > 1:
            c.cx(*q[:2])
        elif k == 2 and n > 2:
            c.ccx(*q[:3])
        elif k == 3 and n > 1:
            c.swap(*q[:2])
        elif k == 4 and n > 2:
            c.cswap(*q[:3])
        elif k == 5:
            c.t(q[0])
        elif k == 6 and n > 1:
            c.cz(*q[:2])
        elif k == 7:
            c.y(q[0])
        elif k == 8 and n > 1:
            c.cp(float(rng.integers(8)) * np.pi / 4, *q[:2])
    return c


def pairs(count):
    """Random pairs with what the matrices say about them."""
    rng = np.random.default_rng(3)
    for t in range(count):
        n = int(rng.integers(1, 5))
        a = random_classical(rng, n, int(rng.integers(1, 14)))
        if t % 3 == 0:
            b = random_classical(rng, n, 3)
        else:
            extra = random_classical(rng, n, 4)
            b = extra.copy().compose(extra.inverse()).compose(a)
            if t % 3 == 2:
                b = b.copy().t(0) if t % 2 else b.copy().x(0)
        clean = [0] if n > 1 and rng.random() < 0.3 else []
        strict = bool(rng.random() < 0.3)
        keep = [x for x in range(1 << n) if not any(x >> q & 1 for q in clean)]
        m = (circuit_unitary(b).conj().T @ circuit_unitary(a))[:, keep]
        d = np.array([m[x, j] for j, x in enumerate(keep)])
        equal = bool(np.all(abs(d - (1 if strict else d[0])) < 1e-9) and abs(abs(d[0]) - 1) < 1e-9)
        yield a, b, {"clean": clean, "up_to_phase": not strict}, equal


def test_random_pairs_agree_with_matrices_and_proofs_check():
    seen = set()
    for a, b, options, equal in pairs(150):
        r = smt_equal(a, b, **options)
        assert r.status == ("equal" if equal else "different")
        seen.add(r.status)
        if equal:
            assert r.proof.check(a, b, **options)
        else:
            assert r.witness
    assert seen == {"equal", "different"}


def test_random_pairs_agree_with_z3():
    pytest.importorskip("z3")
    for a, b, options, equal in pairs(60):
        assert run_smtlib(to_smtlib(a, b, **options)) == ("unsat" if equal else "sat")


def test_adders_and_a_missing_gate():
    a, b = cuccaro(16), increments(16)
    r = smt_equal(a, b, seconds=200)
    assert r.status == "equal" and r.proof.check(a, b)
    wrong = b.copy()
    wrong.instructions.pop(len(wrong.instructions) // 2)
    assert smt_equal(a, wrong).status == "different"


def test_changed_proofs_are_refused():
    a, b = cuccaro(4), increments(4)
    proof = smt_equal(a, b).proof
    wrong = b.copy()
    wrong.instructions.pop(5)
    assert proof.check(a, b)
    assert not proof.check(a, wrong)
    assert not replace(proof, clauses=()).check(a, b)
    assert not replace(proof, merged=proof.merged + ((20, 2),)).check(a, b)
    assert not check_steps([[1, 2]], [[1]])
    assert proof.to_text()


def test_text_for_other_solvers():
    a, b = cuccaro(2), increments(2)
    assert to_dimacs(a, b).startswith(("p cnf", "c "))
    assert "(check-sat)" in to_smtlib(a, b)


def test_a_limit_gives_unknown_not_a_guess():
    assert smt_equal(cuccaro(12), increments(12), max_conflicts=0, seconds=0.0).status == "unknown"


@pytest.mark.parametrize("call, error", [
    (lambda: smt_equal(CircuitIR(1).h(0), CircuitIR(1)), FeatureNotAvailableError),
    (lambda: smt_equal(CircuitIR(1).rz(Parameter("a"), 0), CircuitIR(1)), FeatureNotAvailableError),
    (lambda: smt_equal(CircuitIR(1).p(0.3, 0), CircuitIR(1)), FeatureNotAvailableError),
    (lambda: smt_equal(CircuitIR(1), CircuitIR(2)), ValidationError),
    (lambda: smt_equal(CircuitIR(1), CircuitIR(1), clean=[3]), ValidationError),
])
def test_wrong_inputs(call, error):
    with pytest.raises(error):
        call()


def test_without_z3(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "z3", None)
    with pytest.raises(FeatureNotAvailableError, match="Z3"):
        run_smtlib("(check-sat)")
