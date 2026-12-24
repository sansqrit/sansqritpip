"""V2-113: oracles from formulas; truth tables, clean helper wires and signs."""
import random

import numpy as np
import pytest

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.oracle_a40 import Oracle, Var, table_oracle
from sansqrit.quantum.simulator import circuit_unitary
from sansqrit.reversible_lang_a40 import run_bits

QUESTION = "a + b = 9 && a < b"
EXPECTED = sum(x + y == 9 and x < y for x in range(8) for y in range(8))


def test_text_and_python_give_the_same_oracle():
    o = Oracle(QUESTION, a=3, b=3)
    a, b = Var("a", 3), Var("b", 3)
    p = Oracle((a + b == 9) & (a < b))
    assert (o.truth() == p.truth()).all() and int(o.truth().sum()) == EXPECTED
    r = o.check()
    assert r["correct"] and r["kickback"]


@pytest.mark.parametrize("method", ["kickback", "direct"])
def test_signs_and_helpers_of_the_full_matrix(method):
    o = Oracle("a = 1 || a = 2", a=2)
    k = o.phase(method=method)
    u = circuit_unitary(k.circuit)
    assert k.circuit.n_qubits <= 12
    for x in range(4):  # the inputs are the first wires; everything else comes back as 0
        expected = np.zeros(u.shape[0])
        expected[x] = -1 if x in (1, 2) else 1
        assert abs(u[:, x] - expected).max() < 1e-9


def test_bit_oracle_cleans_its_helpers():
    o = Oracle("a + b = 3", a=2, b=2)
    built = o.bit()
    x = np.arange(16)
    bits = [(x >> q & 1).astype(bool) if q < 4 else np.zeros(16, bool) for q in range(built.circuit.n_qubits)]
    end, turn = run_bits(built.circuit, bits)
    assert not np.any(turn % 1)
    for q in range(built.circuit.n_qubits):  # only the output wire changes: it becomes the value of the formula
        assert np.array_equal(end[q], o.truth() if q == built.output else bits[q])


def test_random_formulas_agree_with_plain_python():
    rnd = random.Random(4)

    def formula(v, d=0):
        if d > 2 or rnd.random() < 0.35:
            return rnd.choice(v) if rnd.random() < 0.7 else rnd.randrange(12)
        x, y = formula(v, d + 1), formula(v, d + 1)
        if isinstance(x, int):
            x = v[0]
        return rnd.choice([
            lambda: x + y, lambda: x * y, lambda: x ^ y, lambda: x < y, lambda: x == y, lambda: x & y,
            lambda: (x >= y) | (x != 3), lambda: ~(x > y), lambda: x >> 1, lambda: x - y])()

    def plain(t, values, width):
        k, mask = t[0], (1 << width) - 1
        if k == "num":
            return t[1]
        if k == "var":
            return values[t[1]]
        if k == "!":
            return int(not plain(t[1], values, width))
        x, y = plain(t[1], values, width), plain(t[2], values, width)
        return {"+": x + y & mask, "*": x * y & mask, "-": x - y & mask, "^": x ^ y, "&": x & y, "|": x | y, ">>": x >> y,
                "<": int(x < y), "=": int(x == y), ">=": int(x >= y), "!=": int(x != y), ">": int(x > y)}[k]

    done = 0
    for _ in range(50):
        e = formula([Var("a", 3), Var("b", 2), Var("c", 2)])
        if isinstance(e, int):
            continue
        o = Oracle(e)
        assert o.check(strategy="bennett")["correct"]
        assert list(o.truth()) == [bool(plain(o.tree, o.split(x), o.width)) for x in range(1 << o.n)]
        done += 1
    assert done > 30


def test_search_and_the_full_circuit():
    s = Oracle(QUESTION, a=3, b=3).search()
    assert s.solutions == EXPECTED and s.success > 0.8
    for o in (s, Oracle("x * x = 4", x=3).search()):
        p = o.probabilities()  # followed gate by gate, with all helper wires
        assert abs(p["success"] - p["expected"]) < 1e-9
        assert o.oracle.value(**{k: v for k, v in p["best"][0].items() if k != "probability"})


def test_table_oracle_on_every_input():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 4):
        table = rng.integers(0, 2, 1 << n)
        u = circuit_unitary(table_oracle(table))
        for x in range(1 << n):
            assert abs(u[x | int(table[x]) << n, x] - 1) < 1e-12


@pytest.mark.parametrize("call, error", [
    (lambda: Oracle("a +", a=2), ValidationError),
    (lambda: Oracle("a = 1"), ValidationError),
    (lambda: Oracle("a = b", a=2), ValidationError),
    (lambda: Oracle("a = 1 )", a=2), ValidationError),
    (lambda: Oracle("a = 1", a=0), ValidationError),
    (lambda: bool(Var("a", 3) < Var("b", 3)), ValidationError),
    (lambda: Var("if", 2), ValidationError),
    (lambda: Var("a", 3) + Var("a", 2), ValidationError),
    (lambda: Var("a", 3) + -1, ValidationError),
    (lambda: Oracle(Var("a", 3) == 1, a=3), ValidationError),
    (lambda: Oracle("a = 1", a=2).value(a=9), ValidationError),
    (lambda: Oracle("a = 1", a=2).phase(method="magic"), ValidationError),
    (lambda: Oracle("a = 1", a=2).search(solutions=9), ValidationError),
    (lambda: Oracle("a = 1", a=30).truth(), ResourceLimitExceeded),
    (lambda: Oracle("a * a * a = 1", a=30), ResourceLimitExceeded),
    (lambda: Oracle("a = 1", a=2).search().probabilities(max_inputs=1), ResourceLimitExceeded),
    (lambda: table_oracle([0, 1, 1]), ValidationError),
    (lambda: table_oracle([0, 2]), ValidationError),
])
def test_wrong_inputs_and_limits(call, error):
    with pytest.raises(error):
        call()


@pytest.mark.parametrize("formula", [
    lambda: "(" * 3000 + "a" + ")" * 3000,
    lambda: "+".join(["a"] * 5000),
    lambda: sum([Var("a", 1)] * 5000, Var("a", 1)),
])
def test_very_deep_formulas_are_refused(formula):
    f = formula()
    with pytest.raises(ResourceLimitExceeded):
        Oracle(f, a=1) if isinstance(f, str) else Oracle(f)
