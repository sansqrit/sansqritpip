"""Quantum games and classroom lessons; every number comes from the simulator and is compared with the textbook value (V2-146).

    python -m sansqrit.lessons_a42            # list
    python -m sansqrit.lessons_a42 chsh       # question, engine result, assumptions

    lesson = run_lesson("grover", marked=5)
    lesson["computed"], lesson["expected"], lesson["assumptions"]
    check_answer("chsh", "0.85")

Each lesson raises ``VerificationError`` if the engine and the textbook value differ. Everything is an ideal, noiseless simulation.
"""
from __future__ import annotations

import itertools
import math
import random
import sys
from typing import Any, Callable

import numpy as np

from .errors import ValidationError, VerificationError
from .quantum.circuit_ir import CircuitIR

__all__ = ["LESSONS", "check_answer", "run_lesson"]

_IDEAL = "ideal simulator: no noise, no loss, exact probabilities"


def _prob(c: CircuitIR) -> np.ndarray:
    return np.abs(c.statevector()) ** 2


def _chsh():
    """Alice and Bob get one random bit each and answer one bit each. They win when a xor b equals x and y."""
    angles_a, angles_b = (0.0, math.pi / 2), (math.pi / 4, -math.pi / 4)
    total = 0.0
    for x, y in itertools.product((0, 1), repeat=2):
        c = CircuitIR(2).h(0).cx(0, 1).ry(-angles_a[x], 0).ry(-angles_b[y], 1)
        total += sum(p for k, p in enumerate(_prob(c)) if ((k & 1) ^ (k >> 1)) == (x & y)) / 4
    classical = max(sum(((a[x] ^ b[y]) == (x & y)) for x in (0, 1) for y in (0, 1)) / 4
                    for a in itertools.product((0, 1), repeat=2) for b in itertools.product((0, 1), repeat=2))
    return {"quantum": total, "classical": classical}, {"quantum": math.cos(math.pi / 8) ** 2, "classical": 0.75}


def _ghz():
    """Three players; inputs have an even number of ones. They win when a xor b xor c equals x or y or z."""
    wins = []
    for inputs in ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)):
        c = CircuitIR(3).h(0).cx(0, 1).cx(0, 2)
        for q, bit in enumerate(inputs):
            if bit:
                c.sdg(q)
            c.h(q)
        wins.append(sum(p for k, p in enumerate(_prob(c)) if bin(k).count("1") % 2 == int(any(inputs))))
    best = 0.0
    for tables in itertools.product(itertools.product((0, 1), repeat=2), repeat=3):
        best = max(best, sum((tables[0][x] ^ tables[1][y] ^ tables[2][z]) == (x | y | z) for x, y, z in ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0))) / 4)
    return {"quantum": float(min(wins)), "classical": best}, {"quantum": 1.0, "classical": 0.75}


def _deutsch_jozsa(secret: int = 5, bits: int = 4):
    """One question to the function tells whether f(x) = secret.x is constant or balanced."""
    if type(bits) is not int or not 1 <= bits <= 10 or type(secret) is not int or not 0 <= secret < 2 ** bits:
        raise ValidationError("bits lies between 1 and 10 and secret below 2**bits")
    c = CircuitIR(bits)
    for q in range(bits):
        c.h(q)
    for q in range(bits):
        if secret >> q & 1:
            c.z(q)
    for q in range(bits):
        c.h(q)
    return {"answer": int(np.argmax(_prob(c))), "certainty": float(_prob(c).max())}, {"answer": secret, "certainty": 1.0}


def _teleport(angle: float = 1.0):
    """Move an unknown qubit with one entangled pair and two classical bits."""
    if not math.isfinite(angle):
        raise ValidationError("the angle is a finite number")
    c = CircuitIR(3).ry(angle, 0).h(1).cx(1, 2).cx(0, 1).h(0).cx(1, 2).cz(0, 2)
    return {"probability_of_one": float(sum(p for k, p in enumerate(_prob(c)) if k >> 2 & 1))}, {"probability_of_one": math.sin(angle / 2) ** 2}


def _grover(marked: int = 3, bits: int = 3):
    """Find one marked item among 2**bits."""
    if type(bits) is not int or not 2 <= bits <= 8 or type(marked) is not int or not 0 <= marked < 2 ** bits:
        raise ValidationError("bits lies between 2 and 8 and marked below 2**bits")
    rounds = math.floor(math.pi / (4 * math.asin(2 ** (-bits / 2))))
    c = CircuitIR(bits)
    for q in range(bits):
        c.h(q)
    for _ in range(rounds):
        for value in (marked, 0):
            zeros = [q for q in range(bits) if not value >> q & 1]
            for q in zeros:
                c.x(q)
            c.mcz(list(range(bits))) if bits > 2 else c.cz(0, 1)
            for q in zeros:
                c.x(q)
            if value == marked:
                for q in range(bits):
                    c.h(q)
        for q in range(bits):
            c.h(q)
    theta = math.asin(2 ** (-bits / 2))
    return {"success": float(_prob(c)[marked]), "rounds": rounds}, {"success": math.sin((2 * rounds + 1) * theta) ** 2, "rounds": rounds}


def _bb84(shots: int = 4000, seed: int = 0):
    """An eavesdropper who measures and resends every qubit causes errors in a quarter of the kept bits."""
    if type(shots) is not int or not 100 <= shots <= 100_000:
        raise ValidationError("shots lies between 100 and 100,000")
    rng = random.Random(seed)

    def measured(bit: int, prepared: int, basis: int) -> int:
        c = CircuitIR(1)
        if bit:
            c.x(0)
        if prepared:
            c.h(0)
        if basis:
            c.h(0)
        return int(rng.random() < _prob(c)[1])

    errors = kept = 0
    for _ in range(shots):
        bit, a, eve, b = (rng.randint(0, 1) for _ in range(4))
        seen = measured(bit, a, eve)
        got = measured(seen, eve, b)
        if a == b:
            kept += 1
            errors += got != bit
    return {"error_rate": errors / kept}, {"error_rate": 0.25}


# name: (title, function, key that the student answers, tolerance, assumptions)
LESSONS: dict[str, tuple[str, Callable, str, float, tuple[str, ...]]] = {
    "chsh": ("The CHSH game", _chsh, "quantum", 0.005, (_IDEAL, "shared pair prepared before the questions", "players do not talk")),
    "ghz": ("The three-player GHZ game", _ghz, "quantum", 0.005, (_IDEAL, "players do not talk")),
    "deutsch-jozsa": ("Deutsch-Jozsa", _deutsch_jozsa, "answer", 0.0, (_IDEAL, "f is promised to be constant or balanced")),
    "teleport": ("Teleportation", _teleport, "probability_of_one", 0.005, (_IDEAL, "the two bits are sent; here as controlled gates")),
    "grover": ("Grover search", _grover, "success", 0.005, (_IDEAL, "exactly one marked item")),
    "bb84": ("Catching an eavesdropper (BB84)", _bb84, "error_rate", 0.01, (_IDEAL, "intercept and resend on every qubit", "seeded random choices")),
}


def run_lesson(name: str, **settings: Any) -> dict[str, Any]:
    if name not in LESSONS:
        raise ValidationError(f"the lessons are {', '.join(LESSONS)}")
    title, function, key, _, assumptions = LESSONS[name]
    try:
        computed, expected = function(**settings)
    except TypeError as e:
        raise ValidationError(f"this lesson does not take these settings: {e}") from e
    for k, want in expected.items():
        allowed = 0.05 if name == "bb84" else 1e-9
        if abs(computed[k] - want) > allowed:
            raise VerificationError(f"lesson {name}: {k} is {computed[k]}, expected {want}")
    return {"name": name, "title": title, "question": " ".join((function.__doc__ or "").split()) + f" What is '{key}'?",
            "computed": computed, "expected": expected, "answer_key": key, "assumptions": list(assumptions)}


def check_answer(name: str, answer: Any, **settings: Any) -> dict[str, Any]:
    out = run_lesson(name, **settings)
    try:
        value = float(answer)
    except (TypeError, ValueError):
        raise ValidationError("answer with a number") from None
    want = out["expected"][out["answer_key"]]
    return {"correct": bool(abs(value - want) <= LESSONS[name][3] + 1e-12), "expected": want, "given": value}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        for name, lesson in LESSONS.items():
            print(f"{name:15} {lesson[0]}")
        return 0
    try:
        out = run_lesson(argv[0])
    except ValidationError as e:
        print(e)
        return 2
    print(out["title"], out["question"], f"engine: {out['computed']}", f"textbook: {out['expected']}", "assumptions: " + "; ".join(out["assumptions"]), sep="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
