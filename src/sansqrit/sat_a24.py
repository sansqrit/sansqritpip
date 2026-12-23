"""SAT-based synthesis of reversible circuits, and amplitudes by weighted model counting.

``sat_synthesis`` asks a SAT solver for a circuit with k gates (or k layers) for k = 0, 1, 2, ... The first answer is therefore
minimal: the solver has refuted every smaller k. It needs OR-Tools. ``amplitude`` turns a circuit into clauses with weights and
counts them exactly in plain Python.
"""
from __future__ import annotations

import cmath
import itertools
import math
import sys
import time
from typing import Any, Mapping, Sequence

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, SolverUnavailableError, ValidationError
from .quantum.circuit_ir import CircuitIR

LIBRARIES = {"X": 1, "CNOT": 2, "Toffoli": 3}


def sat_synthesis(outputs: Sequence[int], *, gates: Sequence[str] = ("X", "CNOT", "Toffoli"), minimise: str = "gates", max_size: int = 12, seconds: float = 60.0, connectivity=None, seed: int = 0) -> tuple[CircuitIR, dict[str, Any]]:
    """Smallest circuit for a reversible function given as ``outputs[input]``, bit k on qubit k.

    ``minimise`` is ``"gates"`` or ``"depth"``; ``connectivity`` limits two-qubit gates to the listed pairs. A linear function with
    ``gates=("CNOT",)`` is encoded by its basis vectors only, so it may have up to 6 qubits, others up to 4.
    """
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        raise SolverUnavailableError("SAT synthesis needs OR-Tools: pip install 'sansqrit[ortools]'") from None
    table = [int(v) for v in outputs]
    n = len(table).bit_length() - 1
    if len(table) < 2 or len(table) != 1 << n or sorted(table) != list(range(len(table))):
        raise ValidationError("outputs must list every number from 0 to 2^n - 1 once")
    if not gates or set(gates) - set(LIBRARIES) or minimise not in {"gates", "depth"} or type(max_size) is not int or not 0 <= max_size <= 40 or not 0 < seconds <= 3600:
        raise ValidationError("gates must be from X, CNOT, Toffoli; minimise is 'gates' or 'depth'; max_size 0 to 40")
    linear = table[0] == 0 and all(table[a ^ b] == table[a] ^ table[b] for a in range(len(table)) for b in (1 << k for k in range(n)))
    if set(gates) == {"CNOT"}:
        if not linear:
            raise ValidationError("CNOT gates alone make linear functions only")
        rows = [1 << k for k in range(n)]
    else:
        rows = list(range(len(table)))
    if n > (6 if len(rows) == n else 4):
        raise ResourceLimitExceeded("at most 6 qubits for linear functions with CNOT gates and 4 otherwise")
    pairs = None if connectivity is None else {frozenset(p) for p in connectivity}
    if pairs is not None and "Toffoli" in gates:
        raise ValidationError("connectivity applies to X and CNOT gates only")
    library = [(tuple(c), t) for name in dict.fromkeys(gates) for t in range(n) for c in itertools.combinations([q for q in range(n) if q != t], LIBRARIES[name] - 1) if pairs is None or not c or frozenset((*c, t)) in pairs]
    start, refuted, solves = time.perf_counter(), 0, []
    for size in range(max_size + 1):
        left = seconds - (time.perf_counter() - start)
        if left <= 0:
            raise ResourceLimitExceeded(f"no answer within {seconds} s; every circuit with fewer than {size} {'gates' if minimise == 'gates' else 'layers'} was ruled out")
        m = cp_model.CpModel()
        state = [[[m.NewConstant(x >> q & 1) for q in range(n)] for x in rows]] + [[[m.NewBoolVar("") for _ in range(n)] for _ in rows] for _ in range(size)]
        picks = []
        for t in range(size):
            pick = [m.NewBoolVar("") for _ in library]
            picks.append(pick)
            if minimise == "gates":
                m.AddExactlyOne(pick)
            else:
                m.AddAtLeastOne(pick)
                for q in range(n):
                    m.AddAtMostOne([p for p, (c, w) in zip(pick, library) if q == w or q in c])
            for x in range(len(rows)):
                old, new = state[t][x], state[t + 1][x]
                for q in range(n):  # nothing acts on q: it stays
                    acts = [p for p, (_, w) in zip(pick, library) if w == q]
                    m.AddBoolOr([*acts, old[q].Not(), new[q]])
                    m.AddBoolOr([*acts, old[q], new[q].Not()])
                for p, (c, w) in zip(pick, library):
                    on = [old[q] for q in c]
                    m.AddBoolOr([p.Not(), *(v.Not() for v in on), old[w], new[w]])
                    m.AddBoolOr([p.Not(), *(v.Not() for v in on), old[w].Not(), new[w].Not()])
                    for v in on:
                        m.AddBoolOr([p.Not(), v, old[w].Not(), new[w]])
                        m.AddBoolOr([p.Not(), v, old[w], new[w].Not()])
        for x, row in enumerate(rows):
            for q in range(n):
                m.Add(state[size][x][q] == (table[row] >> q & 1))
        solver = cp_model.CpSolver()
        solver.parameters.num_workers, solver.parameters.random_seed, solver.parameters.max_time_in_seconds = 1, seed, left
        before = time.perf_counter()
        status = solver.Solve(m)
        solves.append({"size": size, "answer": solver.StatusName(status), "conflicts": int(solver.NumConflicts()), "seconds": time.perf_counter() - before})
        if status == cp_model.INFEASIBLE:
            refuted = size + 1
            continue
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise ResourceLimitExceeded(f"no answer within {seconds} s; every circuit with fewer than {refuted} {'gates' if minimise == 'gates' else 'layers'} was ruled out")
        c = CircuitIR(n)
        for pick in picks:
            for p, (controls, w) in zip(pick, library):
                if solver.Value(p):
                    c.append({0: "X", 1: "CNOT", 2: "Toffoli"}[len(controls)], [*controls, w])
        if [run_bits(c, x) for x in range(len(table))] != table:
            raise ValidationError("the solver's circuit does not compute the function")
        return c, {"gates": len(c), "depth": c.depth(), "minimised": minimise, "proved_minimal": refuted == size, "solves": solves, "checked_inputs": len(table), "seconds": time.perf_counter() - start}
    raise ResourceLimitExceeded(f"no circuit with up to {max_size} {'gates' if minimise == 'gates' else 'layers'}; this was proved")


def run_bits(c: CircuitIR, x: int) -> int:
    """Result of a circuit of X, CNOT and Toffoli gates on a basis state."""
    for i in c:
        if i.name not in LIBRARIES:
            raise ValidationError(f"{i.name} does not map bits to bits")
        *controls, t = i.qubits
        if all(x >> q & 1 for q in controls):
            x ^= 1 << t
    return x


# ------------------------------------------------------------------ weighted model counting
def weighted_count(clauses: Sequence[Sequence[int]], weights: Mapping[int, tuple[complex, complex]], *, max_decisions: int = 2_000_000) -> tuple[complex, dict[str, int]]:
    """Sum over all satisfying assignments of the product of the weights.

    Variables are 1, 2, ...; a clause lists literals, negative for "not". ``weights[v] = (weight if true, weight if false)`` and
    must name every variable. Exact search with unit propagation, separate counting of independent parts, and a cache.
    """
    cs = [frozenset(int(x) for x in c) for c in clauses]
    if any(abs(x) not in weights for c in cs for x in c) or any(v < 1 for v in weights):
        raise ValidationError("every variable needs a weight and a positive number")
    cs = [c for c in cs if not any(-x in c for x in c)]
    stats = {"decisions": 0, "cache_hits": 0, "parts": 0}
    cache: dict[frozenset, complex] = {}
    total = {v: complex(a) + complex(b) for v, (a, b) in weights.items()}

    def set_literal(cs, x):
        return [c - {-x} if -x in c else c for c in cs if x not in c]

    def count(cs, variables) -> complex:
        """Weight of the clauses over exactly these variables."""
        result = 1 + 0j
        variables = set(variables)
        while True:
            unit = next((c for c in cs if len(c) < 2), None)
            if unit is None:
                break
            if not unit:
                return 0j
            x = next(iter(unit))
            result *= weights[abs(x)][0 if x > 0 else 1]
            variables.discard(abs(x))
            cs = set_literal(cs, x)
            if result == 0:
                return 0j
        # Independent parts multiply.
        parent = {}

        def find(a):
            while parent.setdefault(a, a) != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for c in cs:
            vs = [abs(x) for x in c]
            for v in vs[1:]:
                parent[find(v)] = find(vs[0])
            find(vs[0])
        for v in variables - set(parent):
            result *= total[v]
        parts: dict[int, list] = {}
        for c in cs:
            parts.setdefault(find(abs(next(iter(c)))), []).append(c)
        for part in parts.values():
            stats["parts"] += 1
            key = frozenset(part)
            if key not in cache:
                seen: dict[int, float] = {}
                for c in key:
                    for x in c:
                        seen[abs(x)] = seen.get(abs(x), 0.0) + 2.0 ** -len(c)
                v = max(seen, key=lambda a: (seen[a], -a))
                stats["decisions"] += 1
                if stats["decisions"] > max_decisions:
                    raise ResourceLimitExceeded(f"more than {max_decisions} decisions")
                rest = set(seen) - {v}
                cache[key] = sum(w * count(set_literal(list(key), x), rest) for x, w in ((v, weights[v][0]), (-v, weights[v][1])) if w)
            else:
                stats["cache_hits"] += 1
            result *= cache[key]
            if result == 0:
                return 0j
        return result
    depth = sys.getrecursionlimit()
    sys.setrecursionlimit(max(depth, 10_000 + 4 * len(weights)))
    try:
        return count(cs, set(weights)), stats
    finally:
        sys.setrecursionlimit(depth)


_PHASES = {"Z": math.pi, "S": math.pi / 2, "Sdg": -math.pi / 2, "T": math.pi / 4, "Tdg": -math.pi / 4}


def circuit_clauses(circuit: CircuitIR, output: int, initial: int = 0) -> tuple[list[list[int]], dict[int, tuple[complex, complex]], complex]:
    """Clauses, weights and a common factor whose weighted count is <output| circuit |initial>."""
    n = circuit.n_qubits
    if not 0 <= output < 1 << n or not 0 <= initial < 1 << n:
        raise ValidationError("basis state out of range")
    clauses: list[list[int]] = []
    weights: dict[int, list[complex]] = {}

    def new(a=1, b=1):
        weights[len(weights) + 1] = [a, b]
        return len(weights)
    wire = [new() for _ in range(n)]
    clauses += [[v if initial >> q & 1 else -v] for q, v in enumerate(wire)]
    factor = cmath.exp(1j * circuit.global_phase)

    def turn(x, phase):  # multiply by exp(i phase) if the literal is true
        weights[abs(x)][0 if x > 0 else 1] *= cmath.exp(1j * phase)

    def both(*xs):  # new variable equal to the product of literals
        r = new()
        clauses.extend([[-r, x] for x in xs] + [[r, *(-x for x in xs)]])
        return r

    def xor(a, b):
        r = new()
        clauses.extend([[-r, a, b], [-r, -a, -b], [r, -a, b], [r, a, -b]])
        return r
    todo = list(circuit)
    for i in todo:
        q = i.qubits
        if i.condition is not None or not i.is_gate and i.name != "barrier":
            raise FeatureNotAvailableError("amplitudes exist for circuits without measurement, reset or conditions only")
        if i.name in {"I", "barrier"}:
            continue
        if i.name in _PHASES:
            turn(wire[q[0]], _PHASES[i.name])
        elif i.name in {"Rz", "Phase", "U1"}:
            a = i.numeric_params()[0]
            if i.name == "Rz":
                factor *= cmath.exp(-0.5j * a)
            turn(wire[q[0]], a)
        elif i.name in {"CZ", "CCZ", "CP"}:
            turn(both(*(wire[k] for k in q)), i.numeric_params()[0] if i.name == "CP" else math.pi)
        elif i.name == "X":
            wire[q[0]] = -wire[q[0]]
        elif i.name == "Y":
            factor *= 1j
            turn(wire[q[0]], math.pi)
            wire[q[0]] = -wire[q[0]]
        elif i.name == "H":
            v = new()
            turn(both(wire[q[0]], v), math.pi)
            factor *= math.sqrt(0.5)
            wire[q[0]] = v
        elif i.name == "SWAP":
            wire[q[0]], wire[q[1]] = wire[q[1]], wire[q[0]]
        elif i.name in {"CNOT", "Toffoli"}:
            wire[q[-1]] = xor(wire[q[-1]], wire[q[0]] if len(q) == 2 else both(wire[q[0]], wire[q[1]]))
        else:
            raise FeatureNotAvailableError(f"{i.name} has no encoding; use H, X, Y, Z, S, T, Rz, Phase, CNOT, CZ, CP, SWAP, CCZ and Toffoli")
    clauses += [[v if output >> q & 1 else -v] for q, v in enumerate(wire)]
    return clauses, {v: (complex(a), complex(b)) for v, (a, b) in weights.items()}, factor


def amplitude(circuit: CircuitIR, output: int, *, initial: int = 0, max_decisions: int = 2_000_000) -> tuple[complex, dict[str, Any]]:
    """<output| circuit |initial> by weighted model counting. Time depends on the structure of the circuit, not on 2^qubits alone."""
    start = time.perf_counter()
    clauses, weights, factor = circuit_clauses(circuit, output, initial)
    value, stats = weighted_count(clauses, weights, max_decisions=max_decisions)
    return value * factor, {**stats, "variables": len(weights), "clauses": len(clauses), "paths": 2 ** sum(i.name == "H" for i in circuit), "seconds": time.perf_counter() - start}


__all__ = ["sat_synthesis", "run_bits", "weighted_count", "circuit_clauses", "amplitude"]
