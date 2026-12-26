"""From a Clifford+T circuit to instructions for surface code patches: joint measurements, prepared states and corrections kept in software.

    p = compile_logical(circuit)             # prepare, joint measurement of two patches, reading; nothing else
    p.run(seed=1).state()                    # play it with ideal patches; equal to the circuit for every result
    place_qubits(p, rows=2, columns=3)       # where the patches go, and the steps after routing
    plan_factories(p, Factory())             # how many T state factories pay

One *step* is the time of one joint measurement, d rounds of checks at distance d.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import permutations
from typing import Any

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .faults_a36 import Noise, failure_rate
from .quantum.circuit_ir import CircuitIR

ONE = -1  # stands for a constant 1 in a set of results


@dataclass(frozen=True)
class Step:
    """``prepare`` a patch in 0, +, T or Y; measure the ``joint`` word of two patches; ``read`` a patch and give it up.

    The meaning of a result is what was measured, turned around if the results in ``flips`` have odd parity. With ``when`` the step is done only if the
    results named there have odd parity; otherwise its result is 0."""

    kind: str
    patches: tuple[int, ...]
    letters: str
    result: int | None = None
    flips: frozenset[int] = frozenset()
    when: frozenset[int] | None = None

    def text(self) -> str:
        name = lambda s: "+".join("1" if k == ONE else f"r{k}" for k in sorted(s))
        words = " ".join(f"{c}{p}" for c, p in zip(self.letters, self.patches))
        return (f"if {name(self.when)}: " if self.when is not None else "") + f"{self.kind} {words}" + (f" -> r{self.result}" if self.result is not None else "") + (f" flip {name(self.flips)}" if self.flips else "")


@dataclass(frozen=True)
class Gadget:
    """One logical gate that needs time: the data qubits, the letter by which each is touched, and its steps in the program."""

    kind: str
    qubits: tuple[int, ...]
    letters: str
    steps: tuple[int, int]

    @property
    def duration(self) -> int:
        return {"cx": 2, "t": 2, "s": 1}[self.kind]  # a T gate may need a second step for its correction


@dataclass
class LogicalProgram:
    n: int
    steps: list[Step] = field(default_factory=list)
    gadgets: list[Gadget] = field(default_factory=list)
    home: list[int] = field(default_factory=list)  # patch of each qubit
    turned: list[bool] = field(default_factory=list)  # patches whose X and Z have changed places
    frame_x: list[frozenset[int]] = field(default_factory=list)
    frame_z: list[frozenset[int]] = field(default_factory=list)
    outputs: dict[int, int] = field(default_factory=dict)  # classical bit -> result
    results: int = 0
    patches: int = 0

    def text(self) -> str:
        return "\n".join(s.text() for s in self.steps)

    def counts(self) -> dict[str, int]:
        c = {k: sum(g.kind == k for g in self.gadgets) for k in ("cx", "t", "s")}
        return {**c, "joint": sum(s.kind == "joint" for s in self.steps), "steps": len(self.steps), "depth": self.depth()}

    def after(self) -> list[list[int]]:
        """For each gadget the gadgets it has to wait for."""
        last: dict[int, int] = {}
        out = []
        for k, g in enumerate(self.gadgets):
            out.append(sorted({last[q] for q in g.qubits if q in last}))
            for q in g.qubits:
                last[q] = k
        return out

    def tails(self) -> list[int]:
        """Length of the longest chain that starts with each gadget."""
        before, tail = self.after(), [g.duration for g in self.gadgets]
        for k in range(len(tail) - 1, -1, -1):
            for j in before[k]:
                tail[j] = max(tail[j], self.gadgets[j].duration + tail[k])
        return tail

    def depth(self) -> int:
        """Steps with unlimited space and T states: no arrangement is faster."""
        return max(self.tails(), default=0)

    def run(self, *, seed: int = 0, faults: Mapping[int, Any] | None = None) -> "LogicalRun":
        """Play the program with ideal patches. ``faults`` maps a step to ``"flip"`` (its result is wrong) or to {patch: letter} (happens after it)."""
        return LogicalRun(self, seed, dict(faults or {}))


class LogicalRun:
    def __init__(self, program: LogicalProgram, seed: int, faults: dict[int, Any]):
        self.program, self.results = program, {ONE: 1}
        self._rng, self._axes, self._v = np.random.default_rng(seed), [], np.ones((), complex)
        for k, s in enumerate(program.steps):
            fault = faults.get(k)
            if s.when is None or self.parity(s.when):
                self._do(s, fault == "flip")
                if isinstance(fault, Mapping):
                    for p, c in fault.items():
                        if p in self._axes:
                            self._v = self._word(((p, c),))
            elif s.result is not None:
                self.results[s.result] = 0

    def parity(self, s) -> int:
        return sum(self.results[k] for k in s) & 1

    def _word(self, letters):
        from .quantum.matrices import gate_matrix
        v = self._v
        for p, c in letters:
            a = self._axes.index(p)
            v = np.moveaxis(np.tensordot(gate_matrix(c, [], 1), v, axes=(1, a)), 0, a)
        return v

    def _do(self, s: Step, flip: bool) -> None:
        if s.kind == "prepare":
            w = {"0": (1, 0), "+": (1, 1), "T": (1, np.exp(1j * np.pi / 4)), "Y": (1, 1j)}[s.letters]
            if self._v.ndim >= 22:
                raise ResourceLimitExceeded("up to 22 patches at the same time")
            w = np.array(w, complex)
            self._v = np.multiply.outer(self._v, w / np.linalg.norm(w))
            self._axes.append(s.patches[0])
            return
        turned = self._word(zip(s.patches, s.letters))
        r = int(self._rng.random() >= (1 + np.vdot(self._v, turned).real) / 2)
        v = self._v + (1 - 2 * r) * turned
        self._v = v / np.linalg.norm(v)
        self.results[s.result] = r ^ self.parity(s.flips) ^ int(flip)
        if s.kind == "read":  # the patch is in a known state; take it out
            a = self._axes.index(s.patches[0])
            pick = np.take(self._v, 0, a)
            if np.linalg.norm(pick) < 0.5:
                pick = np.take(self._v, 1, a)
            self._v = pick / np.linalg.norm(pick)
            self._axes.pop(a)

    def state(self) -> np.ndarray:
        """The logical state with all corrections applied; qubit 0 is the lowest bit. Only without readings in the circuit."""
        p = self.program
        if p.outputs:
            raise ValidationError("the program reads its qubits; see bits()")
        v, h = self._v, np.array([[1, 1], [1, -1]]) / math.sqrt(2)
        for q in range(p.n):
            a = self._axes.index(p.home[q])
            ops = ([h] if p.turned[q] else []) + ([np.diag([1, -1])] if self.parity(p.frame_z[q]) else []) + ([np.array([[0, 1], [1, 0]])] if self.parity(p.frame_x[q]) else [])
            for m in ops:
                v = np.moveaxis(np.tensordot(m, v, axes=(1, a)), 0, a)
        return np.transpose(v, [self._axes.index(p.home[q]) for q in reversed(range(p.n))]).reshape(-1)

    def bits(self) -> dict[int, int]:
        return {c: self.results[r] for c, r in self.program.outputs.items()}


def compile_logical(circuit: CircuitIR) -> LogicalProgram:
    """Lower a circuit of H, S, T, Pauli, CX, CZ, SWAP, CCX, CCZ gates and final readings.

    H, SWAP and Pauli gates need no step: they are kept in software. CX uses a patch between the two others, S a prepared Y state, T a prepared T state
    and, for one of its two results, an S. Other angles have to be written with these gates first."""
    n = circuit.n_qubits
    if n > 10_000 or len(circuit.instructions) > 1_000_000:
        raise ResourceLimitExceeded("circuit too large")
    p = LogicalProgram(n, home=list(range(n)), turned=[False] * n, frame_x=[frozenset()] * n, frame_z=[frozenset()] * n, patches=n)
    p.steps = [Step("prepare", (q,), "0") for q in range(n)]
    read: set[int] = set()

    def letter(q, c):
        return c if not p.turned[q] else {"X": "Z", "Z": "X"}[c]

    def patch(state, when=None):
        p.patches += 1
        p.steps.append(Step("prepare", (p.patches - 1,), state, when=when))
        return p.patches - 1

    def ask(kind, patches, letters, flips=frozenset(), when=None):
        p.steps.append(Step(kind, tuple(patches), letters, p.results, flips, when))
        p.results += 1
        return p.results - 1

    def quarter(q, when=None):
        y = patch("Y", when)
        m = ask("joint", (p.home[q], y), letter(q, "Z") + "Z", p.frame_x[q], when)
        r = ask("read", (y,), "X", when=when)
        p.frame_z[q] ^= {m, r}

    def gate(name, *q):
        first = len(p.steps)
        if name == "H":
            p.turned[q[0]] ^= True
            p.frame_x[q[0]], p.frame_z[q[0]] = p.frame_z[q[0]], p.frame_x[q[0]]
        elif name in "XYZ":
            if name != "Z":
                p.frame_x[q[0]] ^= {ONE}
            if name != "X":
                p.frame_z[q[0]] ^= {ONE}
        elif name in ("S", "Sdg"):
            quarter(q[0])
            if name == "Sdg":
                p.frame_z[q[0]] ^= {ONE}
            p.gadgets.append(Gadget("s", q, letter(q[0], "Z"), (first, len(p.steps))))
        elif name in ("T", "Tdg"):
            a, t = q[0], patch("T")
            m = ask("joint", (p.home[a], t), letter(a, "Z") + "Z", p.frame_x[a])
            r = ask("read", (t,), "X")
            p.frame_z[a] ^= {r}
            when = frozenset({m}) if name == "T" else frozenset({m, ONE})
            quarter(a, when)
            if name == "Tdg":  # the correction is S-dagger = S Z
                p.frame_z[a] ^= when
            p.gadgets.append(Gadget("t", q, letter(a, "Z"), (first, len(p.steps))))
        elif name == "CX":
            c, t = q
            a = patch("+")
            m1 = ask("joint", (p.home[c], a), letter(c, "Z") + "Z", p.frame_x[c])
            m2 = ask("joint", (a, p.home[t]), "X" + letter(t, "X"), p.frame_z[t])
            m3 = ask("read", (a,), "Z")
            p.frame_x[t] ^= {m1, m3}
            p.frame_z[c] ^= {m2}
            p.gadgets.append(Gadget("cx", q, letter(c, "Z") + letter(t, "X"), (first, len(p.steps))))
        elif name == "CZ":
            gate("H", q[1])
            gate("CX", *q)
            gate("H", q[1])
        elif name == "SWAP":
            a, b = q
            for x in (p.home, p.turned, p.frame_x, p.frame_z):
                x[a], x[b] = x[b], x[a]
        elif name in ("CCX", "CCZ"):
            a, b, c = q
            if name == "CCX":
                gate("H", c)
            for g in (("CX", b, c), ("Tdg", c), ("CX", a, c), ("T", c), ("CX", b, c), ("Tdg", c), ("CX", a, c), ("T", b), ("T", c), ("CX", a, b), ("T", a), ("Tdg", b), ("CX", a, b)):
                gate(*g)
            if name == "CCX":
                gate("H", c)
        else:
            raise FeatureNotAvailableError(f"{name} is not a Clifford+T gate; write it with these gates first")

    names = {"H": "H", "X": "X", "Y": "Y", "Z": "Z", "S": "S", "Sdg": "Sdg", "T": "T", "Tdg": "Tdg", "CNOT": "CX", "CX": "CX", "CZ": "CZ", "SWAP": "SWAP", "Toffoli": "CCX", "CCX": "CCX", "CCZ": "CCZ"}
    names = {k.lower(): v for k, v in names.items()}
    for x in circuit:
        if x.name.lower() in ("barrier", "i", "id"):
            continue
        if x.condition is not None or x.name == "reset" or read & set(x.qubits):
            raise FeatureNotAvailableError("conditions, resets and gates after a reading are not lowered")
        if x.name == "measure":
            q = x.qubits[0]
            p.outputs[x.clbits[0]] = ask("read", (p.home[q],), letter(q, "Z"), p.frame_x[q])
            read.add(q)
            continue
        if x.params:
            raise FeatureNotAvailableError(f"{x.name} with an angle has to be written with Clifford+T gates first")
        gate(names.get(x.name.lower(), x.name), *x.qubits)
    return p


def check_program(circuit: CircuitIR, *, seeds: Sequence[int] = range(5)) -> float:
    """Smallest overlap between the circuit and its program over several random courses of the results. Small circuits without readings."""
    from .algorithms_a22 import run_state
    p, want = compile_logical(circuit), run_state(circuit)
    return min(float(abs(np.vdot(want, p.run(seed=s).state()))) for s in seeds)


# ------------------------------------------------------------------ errors
def measured_rates(distance: int, noise: Noise, *, shots: int = 2000, seed: int = 0) -> dict[str, dict[str, Any]]:
    """Failure rates of the three things patches do, from the decoded experiments of ``patches_a36``: a joint measurement, a CX and one step of waiting.

    X Z words on a patch whose letters have changed places have the same rate as Z Z, as all checks change letters too and the noise treats X, Y, Z alike."""
    from .patches_a36 import joint_measurement, resize, surgery_cnot
    parts = {
        "joint": [joint_measurement(distance, k, noise, known=w) for k, w in (("ZZ", "result"), ("ZZ", "other"))],
        "cx": [surgery_cnot(distance, noise, case=c) for c in ("ZZ", "XX")],
        "wait": [resize((0, 0, distance, distance), (0, 0, distance, distance), noise, rounds=distance, basis=b) for b in "ZX"],
    }
    out = {}
    for k, experiments in parts.items():
        runs = [failure_rate(e.model(), shots=shots, seed=seed + j) for j, e in enumerate(experiments)]
        out[k] = {"rate": min(1.0, sum(r["rate"] for r in runs)), "upper95": min(1.0, sum(r["interval95"][1] for r in runs)), "median_latency_seconds": max(r["median_latency_seconds"] for r in runs),
                  "p99_latency_seconds": max(r["p99_latency_seconds"] for r in runs), "shots": shots, "detectors": max(r["detectors"] for r in runs)}
    return out


def _chances(program: LogicalProgram, rates: Mapping[str, float], t_error: float) -> list[tuple[Gadget, float]]:
    for v in (*rates.values(), t_error):
        if not 0 <= v <= 1:
            raise ValidationError("rates are between 0 and 1")
    one = {"cx": rates["cx"], "s": rates["joint"], "t": 2 * rates["joint"] + t_error}
    return [(g, one[g.kind]) for g in program.gadgets]


def error_budget(program: LogicalProgram, rates: Mapping[str, float], *, t_error: float = 0.0, steps: int | None = None) -> dict[str, float]:
    """Upper limit of the failure rate: the sum over all gadgets and over all waiting patches. ``steps`` is the length after placement."""
    gates = sum(c for _, c in _chances(program, rates, t_error))
    busy = sum(g.duration * len(g.qubits) for g in program.gadgets)
    wait = max(0, (steps or program.depth()) * program.n - busy) * rates["wait"]
    return {"gadgets": gates, "waiting": wait, "total": min(1.0, gates + wait)}


def sample_program(circuit: CircuitIR, rates: Mapping[str, float], *, t_error: float = 0.0, shots: int = 500, seed: int = 0) -> dict[str, Any]:
    """Play the program with random logical errors in its gadgets and count how often the final state is not the right one.

    A failing gadget gives a wrong result or gets a random X, Y or Z on one of its data patches; a bad T state has a Z. The rate stays below the budget
    of the gadgets, as some errors do not matter."""
    from .algorithms_a22 import run_state
    from .qec_a9 import wilson
    if not 1 <= shots <= 100_000:
        raise ResourceLimitExceeded("shot budget")
    p, want, rng, bad = compile_logical(circuit), run_state(circuit), np.random.default_rng(seed), 0
    gadgets = _chances(p, rates, 0.0)
    for shot in range(shots):
        faults: dict[int, Any] = {}
        for g, c in gadgets:
            inside = [k for k in range(*g.steps) if p.steps[k].kind == "joint"]
            if rng.random() < c:
                k = inside[int(rng.integers(len(inside)))]
                data = [x for x in p.steps[k].patches if x < p.n]
                pick = int(rng.integers(4))
                faults[k] = "flip" if pick == 3 else {data[int(rng.integers(len(data)))]: "XYZ"[pick]}
            if g.kind == "t" and rng.random() < t_error:
                faults[g.steps[0]] = {p.steps[g.steps[0]].patches[0]: "Z"}
        bad += bool(abs(np.vdot(want, p.run(seed=int(rng.integers(1 << 31)), faults=faults).state())) < 1 - 1e-6) if faults else 0
    return {"rate": bad / shots, "interval95": wilson(bad, shots), "budget": error_budget(p, rates, t_error=t_error)["gadgets"], "shots": shots}


# ------------------------------------------------------------------ where the patches go
class _Floor:
    """Patches with free lanes on all sides. T and Y states come in at any lane tile on the border. A patch is touched by Z at its upper or lower edge
    and by X at its left or right edge, as in ``patches_a36``."""

    def __init__(self, rows: int, columns: int):
        self.h, self.w = 2 * rows + 1, 2 * columns + 1
        self.slots = [(2 * r + 1, 2 * c + 1) for r in range(rows) for c in range(columns)]
        self.lanes = {(r, c) for r in range(self.h) for c in range(self.w)} - set(self.slots)
        self.border = {(r, c) for r, c in self.lanes if r in (0, self.h - 1) or c in (0, self.w - 1)}

    @staticmethod
    def doors(slot, letter):
        r, c = slot
        return [(r - 1, c), (r + 1, c)] if letter == "Z" else [(r, c - 1), (r, c + 1)]

    def way(self, start, goal, taken):
        """Shortest free way from one of the start tiles to one of the goal tiles."""
        goal, seen, todo = set(goal), {}, deque()
        for s in start:
            if s not in taken:
                seen[s] = None
                todo.append(s)
        while todo:
            x = todo.popleft()
            if x in goal:
                out = [x]
                while seen[x] is not None:
                    x = seen[x]
                    out.append(x)
                return out
            for y in ((x[0] + 1, x[1]), (x[0] - 1, x[1]), (x[0], x[1] + 1), (x[0], x[1] - 1)):
                if y in self.lanes and y not in taken and y not in seen:
                    seen[y] = x
                    todo.append(y)
        return None


def route(program: LogicalProgram, places: Sequence[int], *, rows: int, columns: int) -> dict[str, Any]:
    """Start each gadget as early as its qubits and a free way through the lanes allow; longer remaining chains go first."""
    floor = _Floor(rows, columns)
    if len(places) != program.n or len(set(places)) != program.n or not all(0 <= p < len(floor.slots) for p in places):
        raise ValidationError("one place of its own for every qubit")
    before, tails, g = program.after(), program.tails(), program.gadgets
    waits, users = [len(b) for b in before], [[] for _ in g]
    for k, b in enumerate(before):
        for j in b:
            users[j].append(k)
    ready, busy, now, plan, length = [k for k, w in enumerate(waits) if not w], [], 0, [], 0
    while ready or busy:
        taken = {t for _, _, way in busy for t in way}
        left = []
        for k in sorted(ready, key=lambda k: (-tails[k], k)):
            at = [floor.slots[places[q]] for q in g[k].qubits]
            goal = floor.doors(at[1], g[k].letters[1]) if g[k].kind == "cx" else floor.border
            way = floor.way(floor.doors(at[0], g[k].letters[0]), goal, taken)
            if way is None:
                left.append(k)
                continue
            taken |= set(way)
            length += len(way)
            busy.append((now + g[k].duration, k, way))
            plan.append((now, k, way))
        now, ready = min(b[0] for b in busy), left
        for end, k, _ in [b for b in busy if b[0] == now]:
            for u in users[k]:
                waits[u] -= 1
                if not waits[u]:
                    ready.append(u)
        busy = [b for b in busy if b[0] > now]
    return {"steps": now, "lower_bound": program.depth(), "way_tiles": length, "plan": plan, "tiles": floor.h * floor.w}


def place_qubits(program: LogicalProgram, *, rows: int, columns: int, tries: int = 300, seed: int = 0, method: str = "search") -> dict[str, Any]:
    """Choose a place for each qubit. ``rows``: in order; ``search``: neighbours by use, then exchanges that help; ``all``: every arrangement (small cases)."""
    slots, n = rows * columns, program.n
    if n > slots:
        raise ValidationError("more qubits than places")
    if slots > 400 or len(program.gadgets) * tries > 20_000_000:
        raise ResourceLimitExceeded("placement budget")
    score = lambda places: (lambda r: (r["steps"], r["way_tiles"]))(route(program, places, rows=rows, columns=columns))
    start = list(range(n))
    if method == "all":
        if math.perm(slots, n) > 50_000:
            raise ResourceLimitExceeded("too many arrangements")
        best, tested = min((score(p), p) for p in permutations(range(slots), n)), math.perm(slots, n)
    elif method in ("search", "rows"):
        best, tested = (score(start), tuple(start)), 1
        if method == "search":
            weight = np.zeros((n, n))
            for g in program.gadgets:
                if g.kind == "cx":
                    weight[g.qubits[0], g.qubits[1]] += 1
                    weight[g.qubits[1], g.qubits[0]] += 1
            far = lambda a, b: abs(a // columns - b // columns) + abs(a % columns - b % columns)
            free, places = set(range(slots)), {}
            for q in sorted(range(n), key=lambda q: -weight[q].sum()):
                spot = min(sorted(free), key=lambda s: sum(weight[q, o] * far(s, x) for o, x in places.items()) + 1e-3 * far(s, (rows // 2) * columns + columns // 2))
                places[q] = spot
                free.remove(spot)
            greedy = tuple(places[q] for q in range(n))
            best, rng = min(best, (score(greedy), greedy)), np.random.default_rng(seed)
            for _ in range(tries):
                full = [*best[1], *sorted(set(range(slots)) - set(best[1]))]
                a, b = int(rng.integers(n)), int(rng.integers(slots))
                full[a], full[b] = full[b], full[a]
                best = min(best, (score(full[:n]), tuple(full[:n])))
            tested = tries + 2
    else:
        raise ValidationError("rows, search or all")
    return {"places": list(best[1]), "method": method, "tested": tested, **route(program, best[1], rows=rows, columns=columns)}


# ------------------------------------------------------------------ T state factories
@dataclass(frozen=True)
class Factory:
    """Gives ``batch`` T states every ``steps`` steps with chance ``accept``, else none, and takes ``tiles`` patches of space."""

    batch: int = 1
    steps: int = 11
    accept: float = 1.0
    tiles: int = 11

    def __post_init__(self):
        if self.batch < 1 or self.steps < 1 or not 0 < self.accept <= 1 or self.tiles < 0:
            raise ValidationError("a factory needs a batch, a duration and a chance above 0")


def run_factories(program: LogicalProgram, factory: Factory, count: int, *, buffer: int = 4, seed: int = 0, bad: Sequence[tuple[int, int]] = ()) -> dict[str, Any]:
    """Follow program and factories step by step. A factory whose states do not fit into the buffer waits. ``bad`` names runs that are thrown away, as
    (factory, number of the run). Ways between the patches are not looked at here."""
    if count < 1 or buffer < factory.batch or count > 10_000:
        raise ValidationError("at least one factory and a buffer for one batch")
    g, before, tails = program.gadgets, program.after(), program.tails()
    rng, bad = np.random.default_rng(seed), set(bad)
    waits, users = [len(b) for b in before], [[] for _ in g]
    for k, b in enumerate(before):
        for j in b:
            users[j].append(k)
    ready, busy = [k for k, w in enumerate(waits) if not w], []
    need = sum(x.kind == "t" for x in g)
    left, stock, made, thrown, peak, starved, blocked = need, 0, 0, 0, 0, 0, 0
    ends, runs, full = [factory.steps] * count, [0] * count, [False] * count
    now = 0
    while ready or busy:
        if now > 10_000_000:
            raise ResourceLimitExceeded("the program takes too long")
        for f in range(count):
            if not full[f] and ends[f] == now:
                good = (f, runs[f]) not in bad and rng.random() < factory.accept
                runs[f] += 1
                if good:
                    full[f] = True
                else:
                    thrown += 1
                    ends[f] = now + factory.steps
        for end, k in [b for b in busy if b[0] == now]:
            for u in users[k]:
                waits[u] -= 1
                if not waits[u]:
                    ready.append(u)
        busy = [b for b in busy if b[0] > now]
        moved = True
        wanted = sorted(ready, key=lambda k: (-tails[k], k))
        while moved:  # states move from factories to the buffer to the gadgets within a step
            moved = False
            for f in range(count):
                if full[f] and stock + factory.batch <= buffer:
                    stock, full[f], ends[f], moved = stock + factory.batch, False, now + factory.steps, True
                    made += factory.batch
            peak = max(peak, stock)
            for k in list(wanted):
                if g[k].kind != "t" or stock:
                    stock -= g[k].kind == "t"
                    left -= g[k].kind == "t"
                    wanted.remove(k)
                    busy.append((now + g[k].duration, k))
                    moved = True
        ready = wanted
        if not ready and not busy:
            break
        starved += len(ready)
        blocked += sum(full)
        now += 1
    first = math.ceil(need / (factory.batch * count)) * factory.steps + 2 if need else 0
    return {"steps": now, "lower_bound": max(program.depth(), first), "t_states": need, "made": made, "thrown_away": thrown, "peak_buffer": peak, "gate_steps_waiting": starved, "factory_steps_blocked": blocked, "count": count,
            "volume": now * (4 * program.n + count * factory.tiles + buffer)}


def plan_factories(program: LogicalProgram, factory: Factory = Factory(), *, most: int = 32, buffer: int = 4, seeds: Sequence[int] = range(5)) -> dict[str, Any]:
    """Try 1, 2, ... factories and take the number with the smallest product of time and tiles (4 per data qubit). Stops when more do not shorten the run."""
    rows = []
    for count in range(1, most + 1):
        runs = [run_factories(program, factory, count, buffer=max(buffer, factory.batch), seed=s) for s in (seeds if factory.accept < 1 else [0])]
        rows.append({"count": count, "steps": float(np.mean([r["steps"] for r in runs])), "volume": float(np.mean([r["volume"] for r in runs])), "lower_bound": runs[0]["lower_bound"]})
        if rows[-1]["steps"] <= program.depth() or (count > 2 and rows[-1]["steps"] > rows[-3]["steps"] - 1):
            break
    return {"best": min(rows, key=lambda r: r["volume"]), "rows": rows, "depth": program.depth()}


__all__ = ["ONE", "Step", "Gadget", "LogicalProgram", "LogicalRun", "compile_logical", "check_program", "measured_rates", "error_budget", "sample_program", "route", "place_qubits", "Factory", "run_factories", "plan_factories"]
