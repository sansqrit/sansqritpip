"""Computing by measurements, and computing on a machine that must not learn what it computes.

A circuit becomes a graph of entangled qubits that are measured one after the other, each in a direction that depends on earlier results. If the
client prepares the qubits with secret angles, the server only sees random directions and random results. It learns the graph, nothing else.
Test rounds with known results show whether the server follows the instructions. Quantum messages are protected by a random Clifford circuit.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import binom, hypergeom

from .errors import ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR, Instruction
from .quantum.simulator import apply_matrix, instruction_matrix
from .synthesis_a22 import CliffordTableau, synthesize_clifford, two_qubit_circuit

_H = np.array([[1, 1], [1, -1]]) / math.sqrt(2)


def _turns(u: np.ndarray) -> tuple[float, float, float]:
    """Angles a, b, c with u = P(a) H P(b) H P(c) up to a phase, where P(t) = diag(1, e^{it})."""
    m = abs(u)
    b = 2 * math.atan2(m[1, 0], m[0, 0])
    # P(a) H P(b) H P(c) ~ [[cos, -i sin e^{ic}], [-i sin e^{ia}, cos e^{i(a+c)}]] with half of b
    if m[0, 0] < 1e-9:
        return float(np.angle(u[1, 0] / u[0, 1])), math.pi, 0.0
    if m[1, 0] < 1e-9:
        return float(np.angle(u[1, 1] / u[0, 0])), 0.0, 0.0
    return float(np.angle(u[1, 0] / u[0, 0] * 1j)), b, float(np.angle(u[0, 1] / u[0, 0] * 1j))


@dataclass(frozen=True)
class Pattern:
    """Steps ("new", j), ("link", i, j) and ("measure", i, angle), and the nodes whose results answer the circuit.

    ``after[i]``: the node that takes over the state of node i. All nodes start as |0> + |1>."""

    steps: tuple[tuple, ...]
    wires: tuple[tuple[int, ...], ...]

    @property
    def nodes(self) -> int:
        return sum(len(w) for w in self.wires)

    @property
    def links(self) -> list[tuple[int, int]]:
        return [s[1:] for s in self.steps if s[0] == "link"]

    def report(self) -> dict[str, int]:
        live = most = 0
        for s in self.steps:
            live += (s[0] == "new") - (s[0] == "measure")
            most = max(most, live)
        return {"nodes": self.nodes, "links": len(self.links), "measurements": sum(s[0] == "measure" for s in self.steps), "nodes_at_once": most}


def to_pattern(circuit: CircuitIR) -> Pattern:
    """The circuit as measurements on a graph. Every qubit is measured at the end; bit q of the answer is the last node of wire q."""
    if not circuit.is_bound():
        raise ValidationError("give every angle a value first")
    n = circuit.n_qubits
    steps: list[tuple] = [("new", q) for q in range(n)]
    wires, waiting, count = [[q] for q in range(n)], [_H.astype(complex) for _ in range(n)], n

    def step(q, angle):
        nonlocal count
        i, count = wires[q][-1], count + 1
        steps.extend([("new", count - 1), ("link", i, count - 1), ("measure", i, -angle)])
        wires[q].append(count - 1)

    def flush(q):
        u = waiting[q]
        if abs(abs(np.trace(u)) - 2) > 1e-12:
            a, b, c = _turns(u)
            for angle in (c, b, a, 0.0):
                step(q, angle)
        waiting[q] = np.eye(2, dtype=complex)

    def add(x):
        if not x.is_gate and x.name != "barrier" or x.condition:
            raise ValidationError("the circuit may contain only gates; all qubits are measured at the end")
        if x.name == "barrier" or len(x.qubits) == 0:
            return
        if len(x.qubits) == 1:
            waiting[x.qubits[0]] = instruction_matrix(x) @ waiting[x.qubits[0]]
        elif x.name == "CNOT":
            a, b = x.qubits
            waiting[b] = _H @ waiting[b]
            flush(a)
            flush(b)
            steps.append(("link", wires[a][-1], wires[b][-1]))
            waiting[b] = _H @ waiting[b]
        elif len(x.qubits) == 2:
            for y in two_qubit_circuit(instruction_matrix(x))[0]:
                add(Instruction(y.name, tuple(x.qubits[1 - q] for q in y.qubits), y.params, matrix=y.matrix))
        else:
            raise ValidationError(f"{x.name} acts on {len(x.qubits)} qubits; write it with one- and two-qubit gates first")
    for x in circuit:
        add(x)
    for q in range(n):
        # a measurement in Z equals H and a measurement in X, and that H cancels the last step
        u, waiting[q] = _H @ waiting[q], np.eye(2)
        if abs(abs(np.trace(u)) - 2) > 1e-12:
            a, b, c = _turns(_H @ u)
            for angle in (c, b, a):
                step(q, angle)
        steps.append(("measure", wires[q][-1], 0.0))
    return Pattern(tuple(steps), tuple(tuple(w) for w in wires))


# ------------------------------------------------------------------ the server
class Server:
    """Simulates a server that receives qubits, links and measures them. ``flip`` lists nodes whose results it falsifies; ``noise`` is the chance of a random Pauli error before a measurement."""

    def __init__(self, *, flip: Iterable[int] = (), noise: float = 0.0, seed: int = 0, max_live: int = 18):
        if not 0 <= noise <= 1:
            raise ValidationError("noise is a chance")
        self.flip, self.noise, self.rng, self.max_live = frozenset(flip), noise, np.random.default_rng(seed), max_live
        self.clear()

    def clear(self) -> None:
        self.live: list[int] = []  # the first one is the most significant bit
        self.state = np.ones(1, complex)
        self.seen: list[tuple] = []

    def new(self, node: int, qubit: np.ndarray) -> None:
        if len(self.live) >= self.max_live:
            raise ResourceLimitExceeded(f"more than {self.max_live} nodes at once")
        self.live.append(node)
        self.state = np.kron(self.state, qubit)

    def link(self, a: int, b: int) -> None:
        k = len(self.live)
        ix = np.arange(len(self.state))
        both = (ix >> (k - 1 - self.live.index(a))) & (ix >> (k - 1 - self.live.index(b))) & 1
        self.state = np.where(both == 1, -self.state, self.state)

    def measure(self, node: int, angle: float) -> int:
        j = self.live.index(node)
        v = np.moveaxis(self.state.reshape((2,) * len(self.live)), j, 0).reshape(2, -1)
        if self.noise and self.rng.random() < self.noise:
            e = self.rng.integers(4)
            v = np.array([v[1], v[0]]) if e == 1 else np.array([v[0], -v[1]]) if e == 2 else np.array([-1j * v[1], 1j * v[0]]) if e == 3 else v
        w = np.exp(-1j * angle) * v[1]
        plus, minus = (v[0] + w) / math.sqrt(2), (v[0] - w) / math.sqrt(2)
        p = float(np.sum(abs(minus) ** 2) / np.sum(abs(v) ** 2))
        bit = int(self.rng.random() < p)
        self.state = (minus if bit else plus) / math.sqrt(p if bit else 1 - p)
        self.live.pop(j)
        bit ^= node in self.flip
        self.seen.append((node, angle, bit))
        return bit


# ------------------------------------------------------------------ the client
class Client:
    """Keeps the secrets of one round: the angles of the qubits and the bits that hide the results.

    Angles are multiples of 2 pi / ``grid``. For every fixed row of results the directions told to the server are uniformly random and
    independent of the computation, and so are the qubits: an exact statement about this description, not about a real device."""

    def __init__(self, pattern: Pattern, *, grid: int = 1 << 16, seed: int | None = None, theta: Sequence[int] | None = None, hide: Sequence[int] | None = None):
        if grid < 4 or grid & (grid - 1):
            raise ValidationError("the grid is a power of two, at least 4")
        rng = np.random.default_rng(seed)
        self.pattern, self.grid, n = pattern, grid, pattern.nodes
        self.theta = [int(x) for x in (rng.integers(grid, size=n) if theta is None else theta)]
        self.hide = [int(x) for x in (rng.integers(2, size=n) if hide is None else hide)]
        self.x, self.z, self.result = [0] * n, [0] * n, {}
        self.next = {a: b for w in pattern.wires for a, b in zip(w, w[1:])}

    def qubit(self, node: int) -> np.ndarray:
        return np.array([1, np.exp(2j * math.pi * self.theta[node] / self.grid)]) / math.sqrt(2)

    def linked(self, a: int, b: int) -> None:
        if self.next.get(a) != b:  # a link between two wires carries corrections over
            self.z[a] ^= self.x[b]
            self.z[b] ^= self.x[a]

    def direction(self, node: int, angle: float) -> int:
        step = round(angle / (2 * math.pi) * self.grid)
        return ((-step if self.x[node] else step) + self.theta[node] + self.hide[node] * self.grid // 2) % self.grid

    def told(self, node: int, bit: int) -> None:
        s = bit ^ self.hide[node]
        if node in self.next:
            self.x[self.next[node]], self.z[self.next[node]] = s ^ self.z[node], self.x[node]
        else:
            self.result[node] = s ^ self.z[node]

    def bits(self) -> tuple[int, ...]:
        return tuple(self.result[w[-1]] for w in self.pattern.wires)


def hidden_run(pattern: Pattern, server: Server, *, seed: int | None = 0, grid: int = 1 << 16) -> tuple[int, ...]:
    """One computation on the server without telling it the angles. Returns the bits of all wires."""
    client = Client(pattern, seed=seed, grid=grid)
    server.clear()
    for s in pattern.steps:
        if s[0] == "new":
            server.new(s[1], client.qubit(s[1]))
        elif s[0] == "link":
            server.link(*s[1:])
            client.linked(*s[1:])
        else:
            client.told(s[1], server.measure(s[1], 2 * math.pi * client.direction(s[1], s[2]) / grid))
    return client.bits()


def pattern_counts(pattern: Pattern, *, shots: int = 1000, hidden: bool = False, seed: int = 0) -> dict[str, int]:
    """Results of many runs; wire 0 is the last character. Without ``hidden`` the angles are open."""
    server, out = Server(seed=seed), {}
    for k in range(shots):
        if hidden:
            bits = hidden_run(pattern, server, seed=(seed + 1) * 1_000_003 + k)
        else:
            zero = [0] * pattern.nodes
            client = Client(pattern, theta=zero, hide=zero)
            server.clear()
            for s in pattern.steps:
                if s[0] == "new":
                    server.new(s[1], client.qubit(s[1]))
                elif s[0] == "link":
                    server.link(*s[1:])
                    client.linked(*s[1:])
                else:
                    client.told(s[1], server.measure(s[1], -s[2] if client.x[s[1]] else s[2]))
            bits = client.bits()
        key = "".join(map(str, reversed(bits)))
        out[key] = out.get(key, 0) + 1
    return out


# ------------------------------------------------------------------ checking the server
def colours(pattern: Pattern) -> list[int]:
    """A number per node so that linked nodes differ."""
    near: list[set[int]] = [set() for _ in range(pattern.nodes)]
    for a, b in pattern.links:
        near[a].add(b)
        near[b].add(a)
    out = [-1] * pattern.nodes
    for v in range(pattern.nodes):
        used = {out[w] for w in near[v]}
        out[v] = next(c for c in range(pattern.nodes) if c not in used)
    return out


def test_round(pattern: Pattern, server: Server, *, seed: int = 0) -> bool:
    """Nodes of one random colour are traps, all others are cut out of the graph. The server cannot tell this round from a computation, the client knows every result of the traps."""
    rng, colour, grid = np.random.default_rng(seed), colours(pattern), 1 << 16
    pick = int(rng.integers(max(colour) + 1))
    trap = [c == pick for c in colour]
    theta, hide, dummy = rng.integers(grid, size=pattern.nodes), rng.integers(2, size=pattern.nodes), rng.integers(2, size=pattern.nodes)
    want, good = hide.copy(), True
    server.clear()
    for s in pattern.steps:
        if s[0] == "new":
            j = s[1]
            server.new(j, np.array([1, np.exp(2j * math.pi * theta[j] / grid)]) / math.sqrt(2) if trap[j] else np.eye(2, dtype=complex)[dummy[j]])
        elif s[0] == "link":
            server.link(*s[1:])
            for a, b in (s[1:], s[:0:-1]):
                if trap[a]:
                    want[a] ^= dummy[b]
        else:
            j = s[1]
            angle = (theta[j] + hide[j] * grid // 2) % grid if trap[j] else int(rng.integers(grid))
            bit = server.measure(j, 2 * math.pi * angle / grid)
            good &= not trap[j] or bit == want[j]
    return good


test_round.__test__ = False  # not a test of this package


def checked_run(pattern: Pattern, server: Server, *, computations: int = 21, tests: int = 21, allowed: int = 0, seed: int = 0) -> dict[str, Any]:
    """Computations and tests in random order. The answer is the majority of every bit, given only if at most ``allowed`` tests fail. For circuits with one right answer."""
    if computations < 1 or tests < 1 or allowed < 0:
        raise ValidationError("at least one computation and one test")
    rng = np.random.default_rng(seed)
    kinds = rng.permutation([True] * computations + [False] * tests)
    votes, failed = np.zeros(len(pattern.wires), int), 0
    for compute in kinds:
        s = int(rng.integers(1 << 62))
        if compute:
            votes += hidden_run(pattern, server, seed=s)
        else:
            failed += not test_round(pattern, server, seed=s)
    accepted = failed <= allowed
    size = computations + tests
    return {"accepted": accepted, "failed_tests": failed, "answer": "".join(str(int(2 * v > computations)) for v in reversed(votes)) if accepted else None, "rounds": size, "qubits_sent": size * pattern.nodes, "bits_back": size * pattern.nodes, "messages": size * pattern.nodes}


def cheating_chance(computations: int, tests: int, allowed: int, colours: int) -> float:
    """The best chance that a wrong answer is accepted, for a server that falsifies results in as many rounds as it likes, chosen in advance.

    It has to spoil at least half of the computations, and each spoiled test fails with a chance of at least 1 / colours."""
    n, need, best = computations + tests, math.ceil(computations / 2), 0.0
    for attacked in range(need, n + 1):
        hit = np.arange(need, min(attacked, computations) + 1)
        p = hypergeom.pmf(hit, n, computations, attacked) * binom.cdf(allowed, attacked - hit, 1 / colours)
        best = max(best, float(p.sum()))
    return best


# ------------------------------------------------------------------ protected quantum messages
def random_clifford(n: int, seed: int | np.random.Generator = 0) -> CliffordTableau:
    """Uniformly random Clifford operation."""
    rng, t = np.random.default_rng(seed), CliffordTableau(n)
    rows: list[np.ndarray] = []

    def product(a, b):
        return int(a[:n] @ b[n:] + a[n:] @ b[:n]) % 2

    def fresh():
        """A random vector that commutes with all earlier pairs."""
        v = rng.integers(2, size=2 * n)
        for x, z in zip(rows[::2], rows[1::2]):
            v = (v + product(v, z) * x + product(v, x) * z) % 2
        return v
    for _ in range(n):
        x = fresh()
        while not x.any():
            x = fresh()
        z = fresh()
        while not product(x, z):
            z = fresh()
        rows += [x, z]
    for q in range(n):
        for r, v in ((q, rows[2 * q]), (n + q, rows[2 * q + 1])):
            t.x[r], t.z[r] = v[:n].astype(bool), v[n:].astype(bool)
    t.sign[:] = rng.integers(2, size=2 * n).astype(bool)
    return t


def seal(message: Any, flags: int, *, key: int) -> np.ndarray:
    """Hide a state of some qubits together with ``flags`` zero qubits by a random Clifford circuit. The key is the seed; use it once."""
    v = np.asarray(message, complex)
    n = int(round(math.log2(len(v)))) if v.ndim == 1 and len(v) else 0
    if n < 1 or 1 << n != len(v) or abs(np.linalg.norm(v) - 1) > 1e-9 or not 1 <= flags or n + flags > 12:
        raise ValidationError("a normalized state and at least one flag are needed, at most 12 qubits together")
    v = np.concatenate([v, np.zeros((1 << (n + flags)) - len(v))])
    for x in synthesize_clifford(random_clifford(n + flags, key))[0]:
        v = apply_matrix(v, n + flags, instruction_matrix(x), x.qubits)
    return v


def open_seal(sealed: Any, flags: int, *, key: int) -> tuple[np.ndarray | None, float]:
    """Undo ``seal``. Returns the message if all flags are zero, and the chance of that; ``None`` if it cannot happen."""
    v = np.asarray(sealed, complex)
    n = int(round(math.log2(len(v))))
    if 1 << n != len(v) or not 1 <= flags < n:
        raise ValidationError("this is not a sealed state with so many flags")
    for x in synthesize_clifford(random_clifford(n, key))[0].inverse():
        v = apply_matrix(v, n, instruction_matrix(x), x.qubits)
    good = v[: 1 << (n - flags)]
    p = float(np.sum(abs(good) ** 2))
    return (good / math.sqrt(p) if p > 1e-12 else None), p


def forgery_chance(message_qubits: int, flags: int) -> dict[str, float]:
    """Exact chances, over all keys, for any fixed Pauli error on the sealed state: not noticed at all, and not noticed although the message changed."""
    total = 4 ** (message_qubits + flags) - 1
    return {"accepted": (4**message_qubits * 2**flags - 1) / total, "accepted_and_changed": (4**message_qubits - 1) * 2**flags / total, "bound": 2.0**-flags}


__all__ = ["Pattern", "to_pattern", "Server", "Client", "hidden_run", "pattern_counts", "colours", "test_round", "checked_run", "cheating_chance", "random_clifford", "seal", "open_seal", "forgery_chance"]
