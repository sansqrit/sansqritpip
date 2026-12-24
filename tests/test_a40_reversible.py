"""AR-203: a reversible programming language that runs both ways and becomes circuits."""
import random

import pytest

from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.reversible_lang_a40 import BrokenPromiseError, ReversibleProgram
from sansqrit.smt_a40 import smt_equal

FIBONACCI = "var n:4, a:8, b:8\nprocedure main\n repeat 5\n  a += b\n  a <=> b\n end\nend"
RECURSIVE = """var n:4, x:8, y:8
procedure fib
    if n = 0 then
        x += 1 ; y += 1
    else
        n -= 1
        call fib
        x += y
        x <=> y
    fi x = y
end
procedure main
  call fib
end"""


def test_forwards_and_backwards():
    p = ReversibleProgram(FIBONACCI)
    assert p.run(a=0, b=1) == {"n": 0, "a": 5, "b": 8}
    assert p.run(a=5, b=8, backwards=True) == {"n": 0, "a": 0, "b": 1}
    assert p.inverse().run(a=5, b=8) == {"n": 0, "a": 0, "b": 1}


def test_recursion_runs_but_has_no_circuit():
    p = ReversibleProgram(RECURSIVE)
    out = p.run(n=6)
    assert p.run(out, backwards=True) == {"n": 6, "x": 0, "y": 0}
    with pytest.raises(FeatureNotAvailableError):
        p.compile()


def test_loop():
    p = ReversibleProgram("var num:8, root:8\nprocedure main\n from root = 0 do\n  num -= 2 * root + 1\n  root += 1\n loop\n until num < 2 * root + 1\nend")
    out = p.run(num=77)
    assert out["root"] == 8 and out["num"] == 13
    assert p.run(out, backwards=True) == {"num": 77, "root": 0}


def random_program(rnd):
    def expr(vs, d=0):
        k = rnd.random()
        if not vs:
            return str(rnd.randrange(20))
        if d > 2 or k < 0.3:
            return rnd.choice(vs) if rnd.random() < 0.7 else str(rnd.randrange(20))
        if k < 0.4:
            return f"{rnd.choice(vs)}.{rnd.randrange(3)}"
        if k < 0.5:
            return rnd.choice("!~") + "(" + expr(vs, d + 1) + ")"
        if k < 0.6:
            return "((" + expr(vs, d + 1) + ")" + rnd.choice([" << ", " >> "]) + str(rnd.randrange(5)) + ")"
        return "(" + expr(vs, d + 1) + " " + rnd.choice("+ - * & | ^ = != < <= > >= && ||".split()) + " " + expr(vs, d + 1) + ")"

    def block(vs, d, loc=0):
        out = []
        for _ in range(rnd.randrange(1, 4)):
            k = rnd.random()
            if k < 0.45:
                x = rnd.choice(vs)
                out.append(f"{x} {rnd.choice(['+=', '-=', '^='])} {expr([v for v in vs if v != x])}")
            elif k < 0.55 and "a" in vs and "b" in vs:
                out.append("a <=> b")
            elif k < 0.75 and d < 2:  # a condition on c, which the branches do not change
                sub = [v for v in vs if v != "c"]
                e = expr(["c"])
                out += [f"if {e} then", *block(sub, d + 1), *(["else", *block(sub, d + 1)] if rnd.random() < 0.6 else []), f"fi {e}"]
            elif k < 0.85 and d < 2:
                out += [f"repeat {rnd.randrange(3)}", *block(vs, d + 1), "end"]
            elif d < 2:
                t = f"t{d}{loc}"
                out += [f"local {t}:3 = 5", f"{t} += a", *block([v for v in vs if v != "a"], 3), f"{t} -= a", f"delocal {t} = 5"]
            else:
                out.append(rnd.choice(["call q", "uncall q"]) if {"a", "b", "c"} <= set(vs) else rnd.choice(vs) + " ^= 3")
        return out

    return "\n".join(["var a:4, b:4, c:3", "procedure q", "a += b * c", "b ^= a >> 1", "end", "procedure main", *block(["a", "b", "c"], 0), "end"])


def test_random_programs_equal_their_circuits_on_every_input():
    rnd = random.Random(2)
    done = 0
    for _ in range(60):
        p = ReversibleProgram(random_program(rnd))
        values = {x: rnd.randrange(1 << w) for x, w in p.widths.items()}
        assert ReversibleProgram(p.to_text()).to_text() == p.to_text()
        try:
            out = p.run(values)
        except BrokenPromiseError:
            continue
        assert p.run(out, backwards=True) == values
        assert p.inverse().run(out) == values
        report = p.check(p.compile(), samples=2048)
        assert report["correct"] and report["every_input"]
        done += 1
    assert done > 30


def test_inverse_program_gives_the_inverse_circuit():
    p = ReversibleProgram(FIBONACCI)
    c = p.compile()
    assert p.check(c)["correct"] and c.report
    assert smt_equal(p.inverse().compile().circuit, c.circuit.inverse(), clean=c.helpers).status == "equal"


def test_broken_promises_are_counted():
    p = ReversibleProgram("var x:3, y:3\nprocedure main\n if x = 1 then y += 1 fi y = 1\nend")
    with pytest.raises(BrokenPromiseError):
        p.run(x=0, y=1)
    assert p.check(p.compile())["broken"] > 0


@pytest.mark.parametrize("text", [
    "var x:3\nprocedure m\n x += x\nend",
    "var x:3\nprocedure m\n x + 1\nend",
    "var x:3\nprocedure m\n y += 1\nend",
    "procedure m\nend",
    "var x:3\nprocedure m\n call k\nend",
    "var x:3, y:4\nprocedure m\n x <=> y\nend",
    "var x:3\nprocedure m\n if x then",
    "var x:3, x:3\nprocedure m\nend",
    "var x:3",
    "var x:3\nprocedure m\n x += $\nend",
])
def test_wrong_programs(text):
    with pytest.raises(ValidationError):
        ReversibleProgram(text)


@pytest.mark.parametrize("call, error", [
    (lambda: ReversibleProgram(FIBONACCI, width=2), ValidationError),
    (lambda: ReversibleProgram(FIBONACCI).run(z=1), ValidationError),
    (lambda: ReversibleProgram(FIBONACCI).run(a=256), ValidationError),
    (lambda: ReversibleProgram(FIBONACCI).run(a=-1), ValidationError),
    (lambda: ReversibleProgram(FIBONACCI).run(max_steps=3), ResourceLimitExceeded),
    (lambda: ReversibleProgram(FIBONACCI).compile(max_gates=5), ResourceLimitExceeded),
    (lambda: ReversibleProgram(RECURSIVE).run(n=1, x=1), BrokenPromiseError),
])
def test_wrong_inputs_and_limits(call, error):
    with pytest.raises(error):
        call()


@pytest.mark.parametrize("text", [
    "var x:3\nprocedure m\n x += " + "(" * 3000 + "1" + ")" * 3000 + "\nend",
    "var x:3\nprocedure m\n x += " + "+".join(["1"] * 5000) + "\nend",
    "var x:3\nprocedure m\n" + "repeat 1\n" * 3000 + "x += 1\n" + "end\n" * 3001,
])
def test_very_deep_programs_are_refused(text):
    with pytest.raises(ResourceLimitExceeded):
        ReversibleProgram(text)


def test_long_numbers_and_endless_recursion():
    with pytest.raises(ValidationError):
        ReversibleProgram("var x:3\nprocedure m\n x += " + "9" * 100000 + "\nend")
    with pytest.raises(ResourceLimitExceeded):
        ReversibleProgram("var x:3\nprocedure f\n call f\nend").run()
