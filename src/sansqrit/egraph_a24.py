"""Equality saturation for Clifford+T circuits.

An e-graph stores very many equal programs at once. A program is a list "gate, then the rest"; the rest is a class of equal
lists, so an identity found in one place holds under every prefix. Rewriting only adds equalities, and at the end the cheapest
program of the class is read off. The identities are not written by hand: all gate words up to length 3 on two wires are
multiplied out, and words with the same matrix, including the phase, become a rule.
"""
from __future__ import annotations

import heapq
import itertools
import time
from functools import lru_cache
from typing import Any, Mapping

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR

ONE = ("X", "Z", "H", "S", "Sdg", "T", "Tdg")
TWO = ("CNOT", "CZ", "SWAP")
Gate = tuple[str, tuple[int, ...]]
DEFAULT_COST = {"T": 10.0, "Tdg": 10.0, "CNOT": 5.0, "CZ": 5.0, "SWAP": 15.0, "H": 1.0, "S": 1.0, "Sdg": 1.0, "X": 1.0, "Z": 1.0}


def _letters() -> list[Gate]:
    return [(g, (q,)) for g in ONE for q in (0, 1)] + [("CNOT", (0, 1)), ("CNOT", (1, 0)), ("CZ", (0, 1)), ("SWAP", (0, 1))]


@lru_cache(maxsize=1)
def identities() -> tuple[tuple[tuple[Gate, ...], tuple[Gate, ...]], ...]:
    """Pairs of equal words on wires 0 and 1 (first gate acts first). Longer words point to shortest ones."""
    letters = _letters()
    matrix = {g: CircuitIR(2).append(g[0], g[1]).unitary_matrix() for g in letters}
    groups: dict[bytes, list[tuple[Gate, ...]]] = {}
    for size in range(4):
        for word in itertools.product(letters, repeat=size):
            m = np.eye(4, dtype=complex)
            for g in word:
                m = matrix[g] @ m
            groups.setdefault((np.round(m * 1e6).real.astype(np.int64)).tobytes() + (np.round(m * 1e6).imag.astype(np.int64)).tobytes(), []).append(word)
    length = {w: min(len(v) for v in words) for words in groups.values() for w in words}

    def follows(w) -> bool:
        """True if a rule on two neighbours already shortens or sorts the word."""
        return any(length[w[k:k + 2]] < 2 or not set(w[k][1]) & set(w[k + 1][1]) and w[k][1] > w[k + 1][1] for k in range(len(w) - 1))
    pairs = lambda w: sum(len(qs) == 2 for _, qs in w)
    rules = []
    for words in groups.values():
        best = next(w for w in words if len(w) == length[w])
        for w in words:
            if w == best or len(w) == 3 and follows(w):
                continue
            rules.append((w, best))
            # The way back is needed to pass a gate through another one, but only without extra two-qubit gates.
            if len(w) <= 2 and len(best) == len(w) or len(w) == 3 and pairs(best) and pairs(w) == pairs(best) and len(best) < 3:
                rules.append((best, w))
    return tuple(rules)


class EGraph:
    """Classes of equal gate lists. Class 0 is the empty list."""

    def __init__(self):
        self.parent = [0]
        self.nodes: list[dict[Gate, int]] = [{}]  # class -> {gate: class of the rest}
        self.where: dict[tuple[Gate, int], int] = {}
        self.users: list[set[tuple[Gate, int]]] = [set()]  # nodes whose rest is this class
        self.dirty: list[tuple[int, int]] = []

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def add(self, gate: Gate, rest: int) -> int:
        rest = self.find(rest)
        key = (gate, rest)
        if key in self.where:
            return self.find(self.where[key])
        new = len(self.parent)
        self.parent.append(new)
        self.nodes.append({gate: rest})
        self.users.append(set())
        self.where[key] = new
        self.users[rest].add((gate, new))
        return new

    def add_word(self, word, rest: int) -> int:
        for g in reversed(word):
            rest = self.add(g, rest)
        return rest

    def union(self, a: int, b: int) -> bool:
        """State that two classes are equal, and everything that follows from it. True if this was news."""
        news, todo = False, [(a, b)]
        while todo:
            a, b = (self.find(x) for x in todo.pop())
            if a == b:
                continue
            news = True
            if b == 0 or a != 0 and len(self.users[a]) + len(self.nodes[a]) < len(self.users[b]) + len(self.nodes[b]):
                a, b = b, a
            self.parent[b] = a
            for gate, rest in self.nodes[b].items():
                # Gates are invertible: the same gate in front of equal lists means the rests are equal too.
                if gate in self.nodes[a]:
                    todo.append((self.nodes[a][gate], rest))
                else:
                    self.nodes[a][gate] = rest
            for gate, user in self.users[b]:
                self.where.pop((gate, b), None)
                if (gate, a) in self.where:
                    todo.append((self.where[gate, a], user))
                else:
                    self.where[gate, a] = user
                self.users[a].add((gate, user))
            self.nodes[b], self.users[b] = {}, set()
        return news

    def size(self) -> int:
        return sum(len(n) for n in self.nodes)

    def cheapest(self, root: int, cost: Mapping[str, float]) -> tuple[float, list[Gate]]:
        """Cheapest list in a class: a shortest path from the class to the empty list."""
        root = self.find(root)
        done: dict[int, tuple[float, Gate | None, int]] = {}
        heap = [(0.0, 0, self.find(0), None, 0)]
        count = 0
        while heap:
            c, _, k, gate, rest = heapq.heappop(heap)
            if k in done:
                continue
            done[k] = (c, gate, rest)
            if k == root:
                break
            for g, user in self.users[k]:
                user = self.find(user)
                if user not in done:
                    count += 1
                    heapq.heappush(heap, (c + cost[g[0]], count, user, g, k))
        word, k = [], root
        while k != self.find(0):
            _, g, rest = done[k]
            word.append(g)
            k = rest
        return done[root][0], word


def _trie(n: int) -> dict:
    """All identities on all wires of an n-wire circuit, and the exchange of gates on different wires, as a prefix tree."""
    root: dict[Any, Any] = {}

    def put(left, right):
        node = root
        for g in left:
            node = node.setdefault(g, {})
        node.setdefault(None, []).append(right)
    pairs = list(itertools.permutations(range(n), 2)) or [(0, 1)]

    def move(word, wires):
        return tuple((g, tuple(sorted(wires[q] for q in qs)) if g in {"CZ", "SWAP"} else tuple(wires[q] for q in qs)) for g, qs in word)
    seen = set()
    for left, right in identities():
        for wires in pairs:
            touched = {q for _, qs in (*left, *right) for q in qs}
            if any(wires[q] >= n for q in touched):
                continue
            rule = move(left, wires), move(right, wires)
            if rule not in seen and rule[0] != rule[1] and rule[0]:
                seen.add(rule)
                put(*rule)
    letters = sorted({g for left, _ in seen for g in left})
    for a, b in itertools.permutations(letters, 2):
        if not set(a[1]) & set(b[1]) and ((a, b), (b, a)) not in seen:
            put((a, b), (b, a))
    return root


def saturate(circuit: CircuitIR, *, cost: Mapping[str, float] | None = None, max_nodes: int = 20_000, max_rounds: int = 12, window: int = 24) -> tuple[CircuitIR, dict[str, Any]]:
    """Cheapest circuit found among all rewritings with the identities, for X, Y, Z, H, S, T, CNOT, CZ and SWAP.

    Long circuits are handled in windows of ``window`` gates. ``report["saturated"]`` is true if every rewriting was explored;
    otherwise a limit stopped the search and a cheaper form may exist. The result never costs more than the input.
    """
    start = time.perf_counter()
    prices = {**DEFAULT_COST, **(cost or {})}
    if set(prices) != set(DEFAULT_COST) or any(not np.isfinite(v) or v <= 0 for v in prices.values()):
        raise ValidationError(f"costs must be positive and only for {sorted(DEFAULT_COST)}")
    if not 100 <= max_nodes <= 1_000_000 or not 1 <= max_rounds <= 100 or not 2 <= window <= 200:
        raise ValidationError("limits out of range")
    if circuit.n_qubits > 8:
        raise ResourceLimitExceeded("at most 8 qubits")
    word, phase = [], circuit.global_phase
    for i in circuit:
        if i.name == "I":
            continue
        if i.name == "Y" and i.condition is None:  # Y = i X Z, with Z acting first
            word += [("Z", i.qubits), ("X", i.qubits)]
            phase += np.pi / 2
            continue
        if i.name not in DEFAULT_COST or i.condition is not None or i.label is not None:
            raise FeatureNotAvailableError(f"{i.name} is outside the Clifford+T gates that equality saturation handles")
        word.append((i.name, tuple(sorted(i.qubits)) if i.name in {"CZ", "SWAP"} else i.qubits))
    rules = _trie(circuit.n_qubits)
    total = lambda w: sum(prices[g] for g, _ in w)
    before, saturated, nodes, rounds = total(word), True, 0, 0
    for shift in (0, window // 2) if len(word) > window else (0,):
        pieces = ([word[:shift]] if shift else []) + [word[k:k + window] for k in range(shift, len(word), window)]
        word = []
        for piece in pieces:
            best, full, size, used = _one_window(piece, rules, prices, max_nodes, max_rounds)
            word += best
            saturated, nodes, rounds = saturated and full, max(nodes, size), max(rounds, used)
    out = CircuitIR(circuit.n_qubits, circuit.n_clbits, name=circuit.name, global_phase=phase)
    for g, q in word:
        out.append(g, q)
    ops = [circuit.count_ops(), out.count_ops()]
    return out, {"cost": [before, total(word)], "gates": [len(circuit), len(out)], "t_count": [o.get("T", 0) + o.get("Tdg", 0) for o in ops], "two_qubit_gates": [sum(o.get(g, 0) for g in TWO) for o in ops],
                 "depth": [circuit.depth(), out.depth()], "saturated": saturated and len(word) <= window, "nodes": nodes, "rounds": rounds, "seconds": time.perf_counter() - start}


def _one_window(piece, rules, prices, max_nodes, max_rounds):
    g = EGraph()
    root = g.add_word(piece, 0)
    full, used = False, 0
    for used in range(1, max_rounds + 1):
        found = []
        for k in range(len(g.nodes)):
            if g.parent[k] == k:
                stack = [(k, rules)]
                while stack:
                    here, node = stack.pop()
                    for right in node.get(None, ()):
                        found.append((k, right, here))
                    for gate, rest in g.nodes[here].items():
                        if gate in node:
                            stack.append((g.find(rest), node[gate]))
        news = False
        for k, right, rest in found:
            if len(g.where) > max_nodes:
                break
            news = g.union(k, g.add_word(right, rest)) or news
        if not news:
            full = True
            break
        if len(g.where) > max_nodes:
            break
    return g.cheapest(root, prices)[1], full, g.size(), used


__all__ = ["EGraph", "identities", "saturate", "DEFAULT_COST"]
