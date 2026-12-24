"""Equality of circuits by satisfiability: a small solver with proofs that can be checked, and SMT-LIB text for other solvers.

    r = smt_equal(ripple_adder, other_adder)            # "equal", "different" with an input that shows it, or "unknown"
    r.proof.check(ripple_adder, other_adder)            # follows every step of the proof with other code than the solver
    open("same.smt2", "w").write(to_smtlib(a, b))       # "unsat" from any solver for bit vectors means: equal

Circuits may contain all gates that map bit patterns to bit patterns with a phase: X, CNOT, Toffoli, MCX, SWAP, Fredkin, Z, S, T,
CZ, CCZ, phase gates whose angles are fractions of a turn with a power of two, and so on. A Hadamard gate is refused; for it there
is ``pathsum_a40.prove_equal``. That one works with polynomials, which become long for carries; here a carry is a few clauses.

How it works: both circuits become one network of AND and XOR. Points of the network that agree on random inputs are proved equal
from the inputs to the outputs, each with the help of the earlier ones. What is left is decided at the end.

References: https://smt-lib.org, https://arxiv.org/abs/1612.02353 (the form of the proofs: reverse unit propagation)
"""
from __future__ import annotations

import heapq
import random
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Iterable, Sequence

from .errors import FeatureNotAvailableError, ValidationError
from .quantum.circuit_ir import CircuitIR

MAX_PHASE_BITS = 16
_PERMUTE = {"X", "CNOT", "Toffoli", "MCX", "SWAP", "Fredkin", "DCX", "CZ", "CCZ", "MCZ", "Z", "S", "Sdg", "T", "Tdg", "Phase", "U1", "CP", "Rz", "CRz", "RZZ", "Y", "CY", "I", "barrier", "iSWAP", "fSWAP"}


# ------------------------------------------------------------------- circuits as steps
def _steps(c: CircuitIR) -> tuple[list[tuple], Fraction]:
    """("flip", controls, target), ("swap", a, b) and ("turn", controls or pair, fraction, kind), and the global phase."""
    from .pathsum_a40 import turns
    out: list[tuple] = []
    whole = turns(c.global_phase)
    if set(whole) - {""}:
        raise FeatureNotAvailableError("give the named angles values first")
    total = whole.get("", Fraction(0))
    fixed = {"Z": Fraction(1, 2), "S": Fraction(1, 4), "Sdg": Fraction(3, 4), "T": Fraction(1, 8), "Tdg": Fraction(7, 8), "CZ": Fraction(1, 2), "CCZ": Fraction(1, 2), "MCZ": Fraction(1, 2)}
    for k, i in enumerate(c):
        name, q = i.name, tuple(i.qubits)
        if name in ("I", "barrier"):
            continue
        if name not in _PERMUTE or i.condition is not None:
            raise FeatureNotAvailableError(f"instruction {k} ({name}) does not map bit patterns to bit patterns", remediation="Use pathsum_a40.prove_equal for circuits with superposition.")
        if name in ("X", "CNOT", "Toffoli", "MCX"):
            out.append(("flip", q[:-1], q[-1]))
        elif name in ("Y", "CY"):  # i X Z
            out += [("turn", q, Fraction(1, 2)), ("flip", q[:-1], q[-1])]
            if name == "Y":
                total += Fraction(1, 4)
            else:
                out.append(("turn", q[:1], Fraction(1, 4)))
        elif name == "SWAP":
            out.append(("swap", (), *q))
        elif name == "Fredkin":
            out.append(("swap", q[:1], *q[1:]))
        elif name == "DCX":
            out += [("flip", q[:1], q[1]), ("flip", q[1:], q[0])]
        elif name in ("iSWAP", "fSWAP"):
            out += [("turn", (w,), Fraction(1, 4)) for w in q if name == "iSWAP"] + [("turn", q, Fraction(1, 2)), ("swap", (), *q)]
        elif name in fixed:
            out.append(("turn", q, fixed[name]))
        else:
            t = turns(i.params[0])
            if set(t) - {""}:
                raise FeatureNotAvailableError(f"instruction {k} ({name}) has a named angle; pathsum_a40.prove_equal takes them")
            a = t.get("", Fraction(0))
            if name == "RZZ":
                out += [("turn", q[:1], a), ("turn", q[1:], a), ("turn", q, -2 * a)]
                total -= a / 2
            else:
                out.append(("turn", q, a))
                if name == "CRz":
                    out.append(("turn", q[:1], -a / 2))
                elif name == "Rz":
                    total -= a / 2
    out = [s if s[0] != "turn" else ("turn", s[1], s[2] % 1) for s in out if s[0] != "turn" or s[2] % 1]
    return out, total % 1


def _bits_needed(*steps: Sequence[tuple]) -> int:
    k = 0
    for s in (x for part in steps for x in part if x[0] == "turn"):
        d = s[2].denominator
        if d & (d - 1) or d > 1 << MAX_PHASE_BITS:
            raise FeatureNotAvailableError(f"a phase of {float(s[2]):.6g} turns is not a multiple of 2^-{MAX_PHASE_BITS} turns", remediation="Use pathsum_a40.prove_equal, which takes every angle.")
        k = max(k, d.bit_length() - 1)
    return k


def _follow(steps: Sequence[tuple], x: int) -> tuple[int, Fraction]:
    """What the steps do with one bit pattern."""
    phase = Fraction(0)
    for kind, controls, *rest in steps:
        if not all(x >> q & 1 for q in controls):
            continue
        if kind == "flip":
            x ^= 1 << rest[0]
        elif kind == "turn":
            phase += rest[0]
        elif (x >> rest[0] ^ x >> rest[1]) & 1:
            x ^= 1 << rest[0] | 1 << rest[1]
    return x, phase % 1


# ------------------------------------------------------------------- network
class Net:
    """AND and XOR of literals. A literal is 2 * node + 1 if it is negated; node 0 is the constant 0. Equal nodes exist once."""

    def __init__(self, inputs: int):
        self.inputs = inputs
        self.nodes: list[tuple[str, int, int]] = [("0", 0, 0)] + [("in", 0, 0)] * inputs
        self._known: dict[tuple[str, int, int], int] = {}

    def _node(self, *key: Any) -> int:
        if key not in self._known:
            self._known[key] = len(self.nodes)
            self.nodes.append(key)
        return 2 * self._known[key]

    def and_(self, a: int, b: int) -> int:
        a, b = min(a, b), max(a, b)
        if a == 0 or a == b ^ 1:
            return 0
        return b if a == 1 or a == b else self._node("and", a, b)

    def xor(self, a: int, b: int) -> int:
        flip, a, b = (a ^ b) & 1, min(a & ~1, b & ~1), max(a & ~1, b & ~1)
        return (0 if a == b else b if a == 0 else self._node("xor", a, b)) ^ flip

    def all_(self, items: Iterable[int]) -> int:
        out = 1
        for a in items:
            out = self.and_(out, a)
        return out

    def clauses(self, n: int) -> list[tuple[int, ...]]:
        """The definition of node n."""
        kind, a, b = self.nodes[n]
        p = 2 * n
        if kind == "0":
            return [(1,)]
        if kind == "and":
            return [(p ^ 1, a), (p ^ 1, b), (p, a ^ 1, b ^ 1)]
        if kind == "xor":
            return [(p ^ 1, a, b), (p ^ 1, a ^ 1, b ^ 1), (p, a ^ 1, b), (p, a, b ^ 1)]
        return []

    def values(self, inputs: Sequence[int], width: int) -> list[int]:
        """All nodes for ``width`` input patterns at once; bit j of an integer belongs to pattern j."""
        full, out = (1 << width) - 1, [0, *inputs]
        for kind, a, b in self.nodes[1 + self.inputs:]:
            x, y = out[a >> 1] ^ (full if a & 1 else 0), out[b >> 1] ^ (full if b & 1 else 0)
            out.append(x & y if kind == "and" else x ^ y)
        return out

    def add(self, total: list[int], number: int, enable: int) -> list[int]:
        """total + number * enable, without the carry out of the last bit."""
        out, carry = [], 0
        for k, a in enumerate(total):
            b = enable if number >> k & 1 else 0
            half = self.xor(a, b)
            out.append(self.xor(half, carry))
            carry = self.and_(self.and_(a, b) ^ 1, self.and_(half, carry) ^ 1) ^ 1
        return out


def _wires(net: Net, steps: Sequence[tuple], start: Sequence[int]) -> tuple[list[int], list[tuple[int, Fraction]]]:
    w, phase = list(start), []
    for kind, controls, *rest in steps:
        on = net.all_(w[q] for q in controls)
        if kind == "flip":
            w[rest[0]] = net.xor(w[rest[0]], on)
        elif kind == "turn":
            phase.append((on, rest[0]))
        else:
            a, b = rest
            change = net.and_(on, net.xor(w[a], w[b]))
            w[a], w[b] = net.xor(w[a], change), net.xor(w[b], change)
    return w, phase


# ------------------------------------------------------------------- solver
class Solver:
    """Clause learning with two watched literals. Every clause it learns is written to ``proof``."""

    def __init__(self) -> None:
        self.value: list[int] = []  # of literals: 1 true, -1 false, 0 open
        self.level: list[int] = []
        self.reason: list[Any] = []
        self.watch: list[list[list[int]]] = []
        self.activity: list[float] = []
        self.last: list[int] = []
        self.trail: list[int] = []
        self.ends: list[int] = []
        self.head, self.step, self.broken = 0, 1.0, False
        self.proof: list[tuple[int, ...]] = []
        self.conflicts = 0

    def grow(self, variables: int) -> None:
        for _ in range(variables - len(self.level)):
            self.value += [0, 0]
            self.watch += [[], []]
            self.level.append(0)
            self.reason.append(None)
            self.activity.append(0.0)
            self.last.append(1)

    def add(self, clause: Iterable[int]) -> None:
        """A clause that is given. Call it only between searches."""
        lits = [x for x in dict.fromkeys(clause) if self.value[x] >= 0]
        if any(self.value[x] > 0 or x ^ 1 in lits for x in lits):
            return
        if not lits:
            self.broken = True
        elif len(lits) == 1:
            self._set(lits[0], None)
            self.broken = self._propagate() is not None
        else:
            self._attach(lits)

    def _attach(self, lits: list[int]) -> None:
        self.watch[lits[0]].append(lits)
        self.watch[lits[1]].append(lits)

    def _set(self, lit: int, reason: Any) -> None:
        self.value[lit], self.value[lit ^ 1] = 1, -1
        self.level[lit >> 1], self.reason[lit >> 1] = len(self.ends), reason
        self.trail.append(lit)

    def _propagate(self) -> list[int] | None:
        value, watch = self.value, self.watch
        while self.head < len(self.trail):
            wrong = self.trail[self.head] ^ 1
            self.head += 1
            keep, todo = [], watch[wrong]
            for n, c in enumerate(todo):
                if c[0] == wrong:
                    c[0], c[1] = c[1], wrong
                first = c[0]
                if value[first] > 0:
                    keep.append(c)
                    continue
                for k in range(2, len(c)):
                    if value[c[k]] >= 0:
                        c[1], c[k] = c[k], wrong
                        watch[c[1]].append(c)
                        break
                else:
                    keep.append(c)
                    if value[first] < 0:
                        watch[wrong] = keep + todo[n + 1:]
                        return c
                    self._set(first, c)
            watch[wrong] = keep
        return None

    def _back(self, level: int) -> None:
        if len(self.ends) > level:
            for lit in self.trail[self.ends[level]:]:
                self.value[lit] = self.value[lit ^ 1] = 0
                self.last[lit >> 1] = lit & 1
                if lit >> 1 in self.inside:
                    heapq.heappush(self.heap, (-self.activity[lit >> 1], -(lit >> 1)))
            del self.trail[self.ends[level]:]
            del self.ends[level:]
            self.head = len(self.trail)

    def _learn(self, conflict: list[int]) -> tuple[list[int], int]:
        seen, out, open_, k, now = set(), [], 0, len(self.trail), len(self.ends)
        clause = conflict
        while True:
            for q in clause:
                v = q >> 1
                if v not in seen and self.level[v] > 0 and self.value[q] < 0:
                    seen.add(v)
                    self.activity[v] += self.step
                    if v in self.inside and not self.value[2 * v]:
                        heapq.heappush(self.heap, (-self.activity[v], -v))
                    if self.level[v] == now:
                        open_ += 1
                    else:
                        out.append(q)
            while True:
                k -= 1
                if self.trail[k] >> 1 in seen:
                    break
            lit = self.trail[k]
            open_ -= 1
            if not open_:
                break
            clause = self.reason[lit >> 1]
        # a literal whose reason lies inside the clause says nothing new
        out = [q for q in out if self.reason[q >> 1] is None or any(p >> 1 not in seen and self.level[p >> 1] for p in self.reason[q >> 1] if p != q ^ 1)]
        out.sort(key=lambda q: -self.level[q >> 1])
        self.step *= 1.05
        if self.step > 1e100:
            self.activity = [a / 1e100 for a in self.activity]
            self.step /= 1e100
            self.heap = [(-self.activity[v], -v) for v in self.inside]
            heapq.heapify(self.heap)
        return [lit ^ 1, *out], self.level[out[0] >> 1] if out else 0

    def solve(self, assume: Sequence[int], inside: Iterable[int], *, max_conflicts: int, end: float) -> bool | None:
        """Can all of ``assume`` be true? None if the limits were reached. ``inside`` are the variables that decide this question."""
        self.inside = set(inside)
        self.heap = [(-self.activity[v], -v) for v in self.inside]
        heapq.heapify(self.heap)
        count, pause, restarts = 0, 100, 1
        try:
            while not self.broken:
                bad = self._propagate()
                if bad is not None:
                    self.conflicts += 1
                    count += 1
                    if len(self.ends) <= len(assume):  # follows from the assumptions alone
                        self.proof.append(tuple(a ^ 1 for a in assume))
                        return False
                    clause, level = self._learn(bad)
                    self.proof.append(tuple(clause))
                    self._back(level)
                    if len(clause) > 1:
                        self._attach(clause)
                        self._set(clause[0], clause)
                    elif self.value[clause[0]] < 0:
                        self.broken = True
                    else:
                        self._set(clause[0], None)
                    if count >= max_conflicts or not count & 15 and time.monotonic() > end:
                        return None
                    if count >= pause:
                        restarts += 1
                        pause = count + 100 * (restarts & -restarts)
                        self._back(0)
                    continue
                if len(self.ends) < len(assume):
                    p = assume[len(self.ends)]
                    if self.value[p] < 0:
                        self.proof.append(tuple(a ^ 1 for a in assume))
                        return False
                    self.ends.append(len(self.trail))
                    if not self.value[p]:
                        self._set(p, None)
                    continue
                while self.heap and self.value[-2 * self.heap[0][1]]:
                    heapq.heappop(self.heap)
                if not self.heap:
                    return True
                v = -heapq.heappop(self.heap)[1]
                self.ends.append(len(self.trail))
                self._set(2 * v + self.last[v], None)
            return False
        finally:
            self.model = list(self.value)
            self._back(0)


# ------------------------------------------------------------------- proofs
@dataclass(frozen=True)
class SmtProof:
    """``merged`` says which points of the network are equal; ``clauses`` prove it, and at the end that no difference exists."""

    merged: tuple[tuple[int, int], ...]
    clauses: tuple[tuple[int, ...], ...]

    def check(self, a: Any, b: Any, *, clean: Iterable[int] = (), up_to_phase: bool = True) -> bool:
        """Build the problem again from the circuits and follow the proof by unit propagation. True only if every step holds."""
        from .interop import as_ir
        p = _Problem(as_ir(a), as_ir(b), clean, up_to_phase)
        goals = p.finish(dict(self.merged))
        given = [c for n in range(len(p.net.nodes)) for c in p.net.clauses(n)]
        needed = {c for n, r in self.merged for c in ((2 * n, r ^ 1), (2 * n ^ 1, r))} | {(g ^ 1,) for g in goals}
        shown = set(map(_plain, self.clauses))
        if any(n >= len(p.net.nodes) or r >> 1 >= n for n, r in self.merged) or not all(_plain(c) in shown or 1 in c for c in needed):
            return False
        return check_steps(given, self.clauses)

    def to_text(self) -> str:
        """The clauses in the DRUP form that other checkers read. They belong to ``to_dimacs`` of the same circuits."""
        return "\n".join([*(" ".join(map(str, [*map(_signed, c), 0])) for c in self.clauses), "0"]) + "\n"


def _plain(c: Iterable[int]) -> tuple[int, ...]:
    return tuple(sorted(set(c)))


def _signed(lit: int) -> int:
    return -(lit >> 1) - 1 if lit & 1 else (lit >> 1) + 1


def check_steps(given: Iterable[Sequence[int]], steps: Iterable[Sequence[int]]) -> bool:
    """Does every step follow by unit propagation from the given clauses and the earlier steps? Shares no code with the solver."""
    store: list[tuple[int, ...]] = []
    where: dict[int, list[int]] = {}
    always: set[int] = set()

    def spread(known: set[int], todo: list[int]) -> bool:
        """Put in everything that follows; False if there is a contradiction."""
        while todo:
            lit = todo.pop()
            for k in list(where.get(lit ^ 1, ())):
                free = [x for x in store[k] if x ^ 1 not in known]
                if any(x in known for x in free):
                    continue
                if not free:
                    return False
                if len(free) == 1:
                    known.add(free[0])
                    todo.append(free[0])
                else:  # watch two literals that are not false
                    spot = watched[k]
                    spare = next((x for x in free if x not in spot), None)
                    if spare is not None:
                        where[lit ^ 1].remove(k)
                        where.setdefault(spare, []).append(k)
                        spot.discard(lit ^ 1)
                        spot.add(spare)
        return True
    watched: list[set[int]] = []

    def insert(c: Sequence[int]) -> bool:
        c = _plain(c)
        free = [x for x in c if x ^ 1 not in always]
        if any(x in always or x ^ 1 in free for x in free):
            return True
        if not free:
            return False
        if len(free) == 1:
            always.add(free[0])
            return spread(always, [free[0]])
        store.append(c)
        watched.append({free[0], free[1]})
        for x in free[:2]:
            where.setdefault(x, []).append(len(store) - 1)
        return True
    fine = all([insert(c) for c in given])
    for c in steps:
        if not fine:
            return True  # the clauses contradict each other, so everything follows
        if not any(x in always for x in c):
            known = set(always)
            new = [x ^ 1 for x in _plain(c) if x ^ 1 not in known]
            known.update(new)
            if not any(x ^ 1 in new for x in new) and spread(known, new):
                return False
        fine = insert(c)
    return True


# ------------------------------------------------------------------- the question
class _Problem:
    def __init__(self, a: CircuitIR, b: CircuitIR, clean: Iterable[int], up_to_phase: bool):
        if a.n_qubits != b.n_qubits:
            raise ValidationError(f"the circuits have {a.n_qubits} and {b.n_qubits} qubits")
        self.clean = set(clean)
        if any(type(q) is not int or not 0 <= q < a.n_qubits for q in self.clean):
            raise ValidationError("clean names a qubit that does not exist")
        (sa, ga), (sb, gb) = _steps(a), _steps(b)
        self.steps, self.n = (sa, sb), a.n_qubits
        self.free = [q for q in range(self.n) if q not in self.clean]
        self.bits = _bits_needed(sa, sb)
        self.net = Net(len(self.free))
        start = [0] * self.n
        for k, q in enumerate(self.free):
            start[q] = 2 * (k + 1)
        (self.wa, self.pa), (self.wb, self.pb) = _wires(self.net, sa, start), _wires(self.net, sb, start)
        self.offset = (ga - gb + _follow(sa, 0)[1] - _follow(sb, 0)[1]) % 1  # the phase between the circuits on the input 0
        # a difference that is no matter of rounding
        self.phase_differs = not up_to_phase and min(self.offset, 1 - self.offset) > Fraction(1, 1 << 36)

    def finish(self, merged: dict[int, int]) -> list[int]:
        """Add what compares the outputs and the phases. No difference exists if all returned literals are 0."""
        def same(lit: int) -> int:
            while lit >> 1 in merged and merged[lit >> 1] >> 1 < lit >> 1:
                lit = merged[lit >> 1] ^ lit & 1
            return lit
        goals = [self.net.xor(same(x), same(y)) for x, y in zip(self.wa, self.wb)]
        size, left, extra = 1 << self.bits, {}, 0
        for part, sign in ((self.pa, 1), (self.pb, -1)):
            for lit, t in part:
                lit, v = same(lit), int(t * size) * sign
                if lit & 1:  # v (1 - x)
                    extra, v = extra + v, -v
                left[lit & ~1] = left.get(lit & ~1, 0) + v
        left.pop(0, None)  # the constant 0
        extra -= int(((_follow(self.steps[0], 0)[1] - _follow(self.steps[1], 0)[1]) % 1) * size)
        total = [extra >> k & 1 for k in range(self.bits)]
        for lit, v in sorted(left.items()):
            if v % size:
                total = self.net.add(total, v % size, lit)
        return [g for g in goals + total if g]

    def witness(self, x: int) -> dict[str, Any] | None:
        (ya, pa), (yb, pb) = (_follow(s, x) for s in self.steps)
        (_, za), (_, zb) = (_follow(s, 0) for s in self.steps)
        if ya == yb and (pa - pb - za + zb) % 1 == 0:
            return None
        return {"input": format(x, f"0{self.n}b"), "outputs": (format(ya, f"0{self.n}b"), format(yb, f"0{self.n}b")), "differs_in": "the output" if ya != yb else "the phase against that of the input 0"}


@dataclass(frozen=True)
class SmtResult:
    """``status`` is "equal", "different" or "unknown". An equality comes with a ``proof``, a difference with a ``witness``."""

    status: str
    witness: dict[str, Any] | None
    proof: SmtProof | None
    details: dict[str, Any]

    def __bool__(self) -> bool:
        return self.status == "equal"


def smt_equal(a: Any, b: Any, *, clean: Iterable[int] = (), up_to_phase: bool = True, max_conflicts: int = 200_000, seconds: float = 60.0, seed: int = 0) -> SmtResult:
    """Do two circuits map every bit pattern to the same one with the same phase?

    Qubits in ``clean`` start as 0. Since both circuits are linear, equality for all bit patterns is equality for all states.
    """
    from .interop import as_ir
    begin = time.perf_counter()
    p = _Problem(as_ir(a), as_ir(b), clean, up_to_phase)
    end = time.monotonic() + seconds

    def done(status, witness=None, proof=None, **more):
        return SmtResult(status, witness, proof, {"nodes": len(p.net.nodes), "seconds": time.perf_counter() - begin, **more})
    if p.phase_differs:
        return done("different", {"input": "0" * p.n, "outputs": None, "differs_in": "the phase"})
    rng, m, width = random.Random(seed), len(p.free), 256
    patterns = [rng.getrandbits(width) & ~1 for _ in range(m)]  # pattern 0 is the input 0

    def pattern(j):
        return sum(1 << q for k, q in enumerate(p.free) if patterns[k] >> j & 1)
    for j in range(width):
        w = p.witness(pattern(j))
        if w:
            return done("different", w, conflicts=0, merged=0)
    s, net, merged = Solver(), p.net, {}

    def cone(*lits):
        found, todo = set(), [x >> 1 for x in lits]
        while todo:
            n = todo.pop()
            if n and n not in found:
                found.add(n)
                if net.nodes[n][0] != "in":
                    todo += [net.nodes[n][1] >> 1, net.nodes[n][2] >> 1]
                if n in merged:
                    todo.append(merged[n] >> 1)
        return found

    def ask(assume, conflicts):
        return s.solve(assume, cone(*assume), max_conflicts=min(conflicts, max(1, max_conflicts - s.conflicts)), end=end)

    def seen():
        """The input of the last model, added to the patterns."""
        nonlocal width
        for k in range(m):
            patterns[k] |= (s.model[2 * (k + 1)] > 0) << width
        width += 1
        return pattern(width - 1)
    values, first = net.values(patterns, width), {}

    def name(n):
        v = values[n]
        return (v ^ (1 << width) - 1, 1) if v & 1 else (v, 0)
    n, count = 0, len(net.nodes)
    s.grow(count)
    while n < count:
        for c in net.clauses(n):
            s.add(c)
        sig, flip = name(n)
        r = first.setdefault(sig, 2 * n ^ flip)
        if r >> 1 != n:
            r ^= flip
            answers = []
            for assume in ((2 * n, r ^ 1), (2 * n ^ 1, r)):
                answers.append(ask(assume, 2000))
                if answers[-1] is not False:
                    break
                s.add(a ^ 1 for a in assume)
            if len(answers) == 2 and answers[1] is False:
                merged[n] = r
            elif answers[-1]:
                w = p.witness(seen())
                if w:
                    return done("different", w, conflicts=s.conflicts, merged=len(merged))
                values = net.values(patterns, width)
                first = {}
                for k in range(n + 1):
                    if k not in merged:
                        sig, flip = name(k)
                        first.setdefault(sig, 2 * k ^ flip)
            if time.monotonic() > end:
                return done("unknown", conflicts=s.conflicts, merged=len(merged))
        n += 1
    goals = p.finish(merged)
    s.grow(len(net.nodes))
    for n in range(count, len(net.nodes)):
        for c in net.clauses(n):
            s.add(c)
    for g in goals:
        answer = ask((g,), max_conflicts)
        if answer:
            w = p.witness(seen())
            if w is None:
                raise AssertionError("the solver found a difference that is none")
            return done("different", w, conflicts=s.conflicts, merged=len(merged))
        if answer is None:
            return done("unknown", conflicts=s.conflicts, merged=len(merged))
        s.add((g ^ 1,))
    proof = SmtProof(tuple(merged.items()), tuple(s.proof))
    return done("equal", None, proof, conflicts=s.conflicts, merged=len(merged), steps=len(s.proof))


# ------------------------------------------------------------------- texts for other programs
def to_dimacs(a: Any, b: Any, *, clean: Iterable[int] = (), up_to_phase: bool = True, proof: SmtProof | None = None) -> str:
    """Clauses that can be satisfied exactly if the circuits differ. With ``proof``, those to which its text belongs."""
    from .interop import as_ir
    p = _Problem(as_ir(a), as_ir(b), clean, up_to_phase)
    goals = p.finish(dict(proof.merged) if proof else {})
    clauses = [c for n in range(len(p.net.nodes)) for c in p.net.clauses(n)] + [tuple(goals)] if not p.phase_differs else []
    return "\n".join([f"p cnf {len(p.net.nodes)} {len(clauses)}", *(" ".join(map(str, [*map(_signed, c), 0])) for c in clauses)]) + "\n"


def to_smtlib(a: Any, b: Any, *, clean: Iterable[int] = (), up_to_phase: bool = True) -> str:
    """The same question in SMT-LIB 2 with bit vectors: "unsat" means that the circuits are equal.

    Written from the gates directly, without the network, so another solver also checks the network.
    """
    from .interop import as_ir
    a, b = as_ir(a), as_ir(b)
    p = _Problem(a, b, clean, up_to_phase)  # checks the arguments
    n, k = p.n, max(1, p.bits)

    def vec(value: int, width: int) -> str:
        return f"(_ bv{value % (1 << width)} {width})"
    lines = ["(set-logic QF_BV)", f"(set-info :source |equality of two circuits on {n} qubits|)", f"(declare-const x (_ BitVec {n}))"]
    dirty = sum(1 << q for q in p.clean)
    if dirty:
        lines.append(f"(assert (= (bvand x {vec(dirty, n)}) {vec(0, n)}))")
    ends = []
    for tag, steps in zip("ab", p.steps):
        state, phase = "x", vec(0, k)
        for j, (kind, controls, *rest) in enumerate(steps):
            mask = sum(1 << q for q in controls)
            on = f"(= (bvand {state} {vec(mask, n)}) {vec(mask, n)})"
            if kind == "turn":
                lines.append(f"(define-fun p{tag}{j} () (_ BitVec {k}) (bvadd {phase} (ite {on} {vec(int(rest[0] * (1 << k)), k)} {vec(0, k)})))")
                phase = f"p{tag}{j}"
                continue
            if kind == "swap":
                u, v = rest
                on = f"(and {on} (not (= ((_ extract {u} {u}) {state}) ((_ extract {v} {v}) {state}))))"
            flip = vec(sum(1 << q for q in rest), n)
            lines.append(f"(define-fun s{tag}{j} () (_ BitVec {n}) (bvxor {state} (ite {on} {flip} {vec(0, n)})))")
            state = f"s{tag}{j}"
        ends.append((state, phase))
    (sa, pa), (sb, pb) = ends
    zero = int(((_follow(p.steps[0], 0)[1] - _follow(p.steps[1], 0)[1]) % 1) * (1 << k))
    lines.append("(assert true)" if p.phase_differs else f"(assert (not (and (= {sa} {sb}) (= (bvsub {pa} {pb}) {vec(zero, k)}))))")
    return "\n".join([*lines, "(check-sat)"]) + "\n"


def run_smtlib(text: str, *, seconds: float = 60.0) -> str:
    """Give SMT-LIB text to Z3: "sat", "unsat" or "unknown"."""
    try:
        import z3
    except ImportError:
        raise FeatureNotAvailableError("Z3 is not installed", remediation="pip install 'sansqrit[smt]', or give the text to another solver.") from None
    s = z3.Solver()
    s.set("timeout", int(seconds * 1000))
    s.from_string(text)
    return str(s.check())


__all__ = ["Net", "SmtProof", "SmtResult", "Solver", "check_steps", "run_smtlib", "smt_equal", "to_dimacs", "to_smtlib"]
