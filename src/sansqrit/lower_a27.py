"""Lower a circuit of 1 to 500 qubits to small local matrices, and answer where a result came from.

    p = lower(circuit)                       # structure once; angles stay open
    state, report = p.run({"theta": 0.3})    # only basis states with an amplitude are held
    t = p.trace(output, {"theta": 0.3})      # the source gates and paths behind one amplitude
    t.replay()                               # the amplitude again, from the trace alone

Nothing here builds a matrix of size 2^n. The cost is the number of basis states that have an amplitude, which can still double
with every gate: ``forecast`` gives a bound before running and ``run`` stops at ``max_support``.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .matrix_engine import SparseMatrix
from .quantum.circuit_ir import CircuitIR, Instruction
from .quantum.simulator import instruction_matrix

MAX_QUBITS = 500


def _bound(ins: Instruction, values: Mapping[Any, float]) -> Instruction:
    if not ins.parameters:
        return ins
    return replace(ins, params=tuple(x if isinstance(x, (int, float)) else float(x.evaluate(values)) for x in ins.params))


def _pattern(ins: Instruction) -> np.ndarray:
    """Entries that can be nonzero for some angle. For a fixed gate these are its nonzero entries."""
    if not ins.parameters:
        return instruction_matrix(ins) != 0
    found = None
    for seed in range(4):  # angles without a special relation; an entry that vanishes at all four vanishes for the gate family
        rng = np.random.default_rng(seed)
        m = np.abs(instruction_matrix(_bound(ins, {q: float(rng.uniform(0.3, 1.2)) for q in ins.parameters}))) > 1e-13
        found = m if found is None else found | m
    return found


def _embed(m: np.ndarray, own: Sequence[int], wires: Sequence[int]) -> np.ndarray:
    """A matrix on ``own`` as a matrix on ``wires``; the first wire is the highest bit in both."""
    k, places = len(wires), [wires.index(q) for q in own]
    rest = [i for i in range(k) if i not in places]
    full = np.kron(m, np.eye(1 << len(rest), dtype=m.dtype))
    order = [0] * k
    for new, old in enumerate(places + rest):
        order[old] = new
    return full.reshape((2,) * (2 * k)).transpose(order + [k + i for i in order]).reshape(1 << k, 1 << k)


@dataclass(frozen=True)
class Step:
    """One local matrix: its wires (first is the highest bit), the source gates it stands for, and its possible nonzero entries."""
    wires: tuple[int, ...]
    sources: tuple[int, ...]
    rows: tuple[tuple[int, ...], ...]  # for each local input, the local outputs
    offsets: tuple[int, ...]  # the bits of each local number at their places in the register

    @property
    def mask(self) -> int:
        return self.offsets[-1]

    @property
    def branch(self) -> int:
        return max(map(len, self.rows))

    @property
    def work(self) -> float:
        return sum(map(len, self.rows)) / len(self.rows)


def _step(wires: Sequence[int], sources: Sequence[int], pattern: np.ndarray) -> Step:
    k = len(wires)
    return Step(tuple(wires), tuple(sources), tuple(tuple(map(int, np.flatnonzero(pattern[:, c]))) for c in range(1 << k)),
                tuple(sum(((r >> (k - 1 - i)) & 1) << q for i, q in enumerate(wires)) for r in range(1 << k)))


def _grow(support: int, step: Step, touched: int) -> int:
    """An upper bound of the number of basis states after a step. ``touched`` has a bit for each qubit that an earlier step used."""
    return min(support * step.branch, 1 << (touched | step.mask).bit_count()) if step.branch > 1 else support


class LoweredCircuit:
    """Made by ``lower``. The structure does not depend on angles; ``fingerprint`` names it."""

    def __init__(self, circuit: CircuitIR, steps: list[Step], patterns: list[np.ndarray], notes: list[dict[str, Any]]):
        self.circuit, self.steps, self._patterns, self.decisions = circuit, steps, patterns, notes
        self.width = circuit.n_qubits
        self.fingerprint = hashlib.sha256(json.dumps(["lowered-1", self.width, [[s.wires, s.rows] for s in steps]], separators=(",", ":")).encode()).hexdigest()

    # -------------------------------------------------------------- values
    def _values(self, parameters: Any) -> dict[Any, float]:
        from .quantum.gradients import _values_map
        names = self.circuit.parameters
        if not names:
            return {}
        v = _values_map(self.circuit, parameters if parameters is not None else {})
        if set(v) != set(names) or not all(math.isfinite(x) for x in v.values()):
            raise ValidationError(f"finite values for {[str(p) for p in names]} are needed")
        return v

    def matrices(self, parameters: Any = None) -> list[np.ndarray]:
        """The local matrix of every step for these angles."""
        v = self._values(parameters)
        out = []
        for s in self.steps:
            m = np.eye(1 << len(s.wires), dtype=complex)
            for k in s.sources:
                ins = _bound(self.circuit.instructions[k], v)
                m = _embed(instruction_matrix(ins), ins.qubits, s.wires) @ m if len(s.sources) > 1 else instruction_matrix(ins).astype(complex)
            out.append(m)
        return out

    # -------------------------------------------------------------- running
    def forecast(self, support: int = 1) -> dict[str, Any]:
        """Upper bounds without computing: basis states after each step and multiplications in total."""
        touched = 0
        start = support
        sizes, work = [], 0
        for s in self.steps:
            work += support * s.branch
            support = support * s.branch if start > 1 else _grow(support, s, touched)  # a given state may use any qubit
            support = min(support, 1 << self.width)
            touched |= s.mask
            sizes.append(support)
        return {"max_support": max(sizes, default=support), "multiplications": work, "after_each_step": sizes}

    def _start(self, state: Mapping[int, complex] | None) -> tuple[np.ndarray, np.ndarray]:
        state = {0: 1.0} if state is None else state
        if not state or any(type(k) is not int or not 0 <= k < 1 << self.width for k in state):
            raise ValidationError("a state needs basis numbers within the register")
        keys = np.empty(len(state), dtype=object)
        keys[:] = sorted(state)
        amps = np.array([state[k] for k in keys], dtype=complex)
        if not np.isfinite(amps).all():
            raise ValidationError("amplitudes must be finite")
        return (keys.astype(np.int64) if self.width <= 62 else keys), amps

    @staticmethod
    def _apply(s: Step, m: np.ndarray, keys: np.ndarray, amps: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray, int]:
        local = np.zeros(len(keys), dtype=np.int64)
        for q in s.wires:
            local = local * 2 + ((keys >> q) & 1).astype(np.int64)
        base = keys & ~s.mask
        out_k, out_a = [], []
        for c in np.unique(local):
            here = np.flatnonzero(local == c)
            for r in s.rows[c]:
                out_k.append(base[here] | s.offsets[r])
                out_a.append(amps[here] * m[r, c])
        k, a = np.concatenate(out_k), np.concatenate(out_a)
        if s.branch > 1:
            k, at = np.unique(k, return_inverse=True)
            a = np.bincount(at, a.real, len(k)) + 1j * np.bincount(at, a.imag, len(k))
        else:
            order = np.argsort(k)
            k, a = k[order], a[order]
        made = sum(map(len, out_k))
        keep = np.flatnonzero(a)
        if len(keep) > limit:
            raise ResourceLimitExceeded(f"the state has {len(keep)} basis states, more than {limit}")
        return k[keep], a[keep], made

    def run(self, parameters: Any = None, state: Mapping[int, complex] | None = None, *, max_support: int = 1 << 18, _keep: list | None = None) -> tuple[dict[int, complex], dict[str, Any]]:
        """The state after the circuit as {basis number: amplitude}, and what it took. Amplitudes that are exactly 0 are left out."""
        from .planner_a31 import enter
        enter("basis", self.width)
        keys, amps = self._start(state)
        per_step, total, peak, moved = [], 0, len(keys), 0
        for s, m in zip(self.steps, self.matrices(parameters)):
            if _keep is not None:
                _keep.append((keys, amps))
                if sum(len(k) for k, _ in _keep) > 4 * max_support:
                    raise ResourceLimitExceeded("the states between the steps are too large to trace")
            before = len(keys)
            if before * s.branch > 4 * max_support:
                raise ResourceLimitExceeded(f"step {len(per_step)} may make {before * s.branch} terms; allowed are {4 * max_support}")
            keys, amps, made = self._apply(s, m, keys, amps, max_support)
            total += made
            moved += 0 if s.branch == 1 and all(r == (c,) for c, r in enumerate(s.rows)) else made
            peak = max(peak, len(keys))
            per_step.append((before, len(keys), made))
        phase = np.exp(1j * float(self.circuit.global_phase))
        out = {int(k): complex(a) for k, a in zip(keys, amps * phase if phase != 1 else amps)}
        if not np.isfinite(amps).all():
            raise ValidationError("the result is not finite")
        return out, {"steps": len(self.steps), "gates": sum(len(s.sources) for s in self.steps), "multiplications": total, "amplitudes_moved": moved, "peak_support": peak, "final_support": len(out), "per_step": per_step}

    def matrix(self, parameters: Any = None, *, columns: Sequence[int] | None = None, max_entries: int = 1 << 18) -> SparseMatrix:
        """The matrix of the circuit, or only some of its columns, as sparse entries."""
        size = 1 << self.width
        if columns is None:
            if self.width > 12:
                raise ResourceLimitExceeded("name the columns for more than 12 qubits")
            columns = range(size)
        entries: dict[tuple[int, int], complex] = {}
        for c in columns:
            for k, a in self.run(parameters, {c: 1.0}, max_support=max_entries)[0].items():
                entries[k, c] = a
            if len(entries) > max_entries:
                raise ResourceLimitExceeded(f"more than {max_entries} entries")
        return SparseMatrix.from_entries((size, size), entries)

    # -------------------------------------------------------------- where a result comes from
    def trace(self, output: int, parameters: Any = None, state: Mapping[int, complex] | None = None, *, max_terms: int = 100_000, max_support: int = 1 << 16) -> "Trace":
        """All products behind the amplitude of one basis state, with the gates of the source circuit they belong to."""
        if type(output) is not int or not 0 <= output < 1 << self.width:
            raise ValidationError("the output must be a basis number within the register")
        kept: list = []
        final, _ = self.run(parameters, state, max_support=max_support, _keep=kept)
        needed, terms, acts, count = {output}, [], [], 0
        for s, m, (keys, amps) in zip(reversed(self.steps), reversed(self.matrices(parameters)), reversed(kept)):
            have = {int(k): complex(a) for k, a in zip(keys, amps)}
            at = {o: i for i, o in enumerate(s.offsets)}
            here, before = [], set()
            for out in sorted(needed):
                r = at[out & s.mask]
                for c in range(len(s.offsets)):
                    if r in s.rows[c] and m[r, c] != 0:
                        inp = (out & ~s.mask) | s.offsets[c]
                        before.add(inp)  # also if it is empty: an earlier gate may be the reason
                        count += 1
                        if count > max_terms:
                            raise ResourceLimitExceeded(f"the trace has more than {max_terms} products")
                        if inp in have:
                            here.append((out, inp, complex(m[r, c])))
            # A step matters if it moves or scales an amplitude, and also if it takes away one that was at a needed place.
            kept_as_is = {o for o, i, f in here if o == i and f == 1}
            acts.append(len(s.sources) > 1 or any(o != i or f != 1 for o, i, f in here) or any(o in have and o not in kept_as_is for o in needed))
            terms.append(here)
            needed = before
        first = {k: complex(a) for k, a in zip(*self._start(state)) if int(k) in needed}
        return Trace(output, final.get(output, 0j), complex(np.exp(1j * float(self.circuit.global_phase))), {int(k): a for k, a in first.items()}, terms[::-1], [s.sources for s in self.steps], acts[::-1],
                     [i.name for i in self.circuit.instructions])


@dataclass(frozen=True)
class Trace:
    """``terms[k]`` holds (output, input, factor) of step k. Following them from ``start`` gives the amplitude again."""
    output: int
    amplitude: complex
    phase: complex
    start: Mapping[int, complex]
    terms: list[list[tuple[int, int, complex]]]
    sources: list[tuple[int, ...]]
    acts: list[bool]
    names: list[str]

    def replay(self) -> complex:
        now = dict(self.start)
        for step in self.terms:
            after: dict[int, complex] = {}
            for out, inp, factor in step:
                after[out] = after.get(out, 0j) + now.get(inp, 0j) * factor
            now = after
        return now.get(self.output, 0j) * self.phase

    @property
    def gates(self) -> list[int]:
        """Numbers of the source gates behind this amplitude: removing a gate that is not named cannot change it.

        A gate that only multiplies by 1 in place is left out, unless it was joined with others into one step."""
        return sorted({g for used, src in zip(self.acts, self.sources) if used for g in src})

    @property
    def paths(self) -> int:
        """How many paths lead from the start to this amplitude. They can cancel."""
        now = {k: 1 for k in self.start}
        for step in self.terms:
            after: dict[int, int] = {}
            for out, inp, _ in step:
                after[out] = after.get(out, 0) + now.get(inp, 0)
            now = after
        return now.get(self.output, 0)

    def text(self, *, lines: int = 40) -> str:
        out = [f"amplitude of {self.output:b}: {self.amplitude:.6g}, {self.paths} paths, gates {self.gates}"]
        for step, src in zip(self.terms, self.sources):
            for o, i, f in step:
                out.append(f"  {'+'.join(f'{g}:{self.names[g]}' for g in src)}  {i:b} -> {o:b}  x {f:.6g}")
        return "\n".join(out[:lines] + ([f"  ... {len(out) - lines} more lines"] if len(out) > lines else []))


def lower(circuit: CircuitIR, *, fuse: bool = True, max_wires: int = 3, max_steps: int = 100_000) -> LoweredCircuit:
    """Turn a circuit of gates into local matrices.

    With ``fuse`` a gate joins an earlier step if no step between them touches its wires and the forecast of multiplications gets
    smaller. ``decisions`` lists each choice with both numbers. Measurements at the very end are left out; other measurements,
    resets and conditions are refused.
    """
    if not isinstance(circuit, CircuitIR) or not 1 <= circuit.n_qubits <= MAX_QUBITS:
        raise ValidationError(f"a circuit with 1 to {MAX_QUBITS} qubits is needed")
    if type(max_wires) is not int or not 1 <= max_wires <= 8:
        raise ValidationError("max_wires must be 1 to 8")
    items, measured = [], set()
    for k, ins in enumerate(circuit.instructions):
        if ins.name == "barrier":
            continue
        if ins.name == "measure" and ins.condition is None:
            measured |= set(ins.qubits)
            continue
        if not ins.is_gate or ins.condition is not None or measured & set(ins.qubits):
            raise ValidationError(f"instruction {k} ({ins.name}) is not a plain gate; only measurements at the end are allowed besides gates")
        if len(ins.qubits) > 8:
            raise ResourceLimitExceeded(f"instruction {k} acts on {len(ins.qubits)} qubits; the limit is 8")
        items.append((k, ins))
    if len(items) > max_steps:
        raise ResourceLimitExceeded(f"the circuit has {len(items)} gates, more than {max_steps}")
    steps: list[Step] = []
    patterns: list[np.ndarray] = []
    before: list[tuple[int, int]] = []  # for each step: bound of the support before it, and the qubits used before it
    last: dict[int, int] = {}  # last step on each wire
    touched = 0
    support, notes = 1, []
    for k, ins in items:
        p = _pattern(ins)
        single = _step(ins.qubits, (k,), p)
        at = max((last[q] for q in ins.qubits if q in last), default=None)
        if fuse and at is not None:
            old = steps[at]
            wires = tuple(old.wires) + tuple(q for q in ins.qubits if q not in old.wires)
            # The joined step replaces ``old``. New wires must not have been used in between, which ``at`` being the last user ensures.
            if len(wires) <= max(max_wires, len(old.wires)) and all(last.get(q, -1) <= at for q in wires if q in ins.qubits):
                joined = (_embed(p.astype(np.int64), ins.qubits, wires) @ _embed(patterns[at].astype(np.int64), old.wires, wires)) != 0
                if not any(circuit.instructions[g].parameters for g in (*old.sources, k)):
                    m = np.eye(1 << len(wires), dtype=complex)
                    for g in (*old.sources, k):
                        i = circuit.instructions[g]
                        m = _embed(instruction_matrix(i), i.qubits, wires) @ m
                    joined &= m != 0  # exact zeros only; what rounding leaves over stays
                new = _step(wires, (*old.sources, k), joined)
                n, used = before[at]
                separate, together = n * old.work + _grow(n, old, used) * single.work, n * new.work
                take = together < separate
                notes.append({"gate": k, "with": old.sources, "separate": separate, "together": together, "fused": take})
                if take:
                    steps[at], patterns[at] = new, joined
                    last.update({q: max(last.get(q, -1), at) for q in wires})
                    touched |= new.mask
                    support = min(support * single.branch, 1 << touched.bit_count())
                    continue
        steps.append(single)
        patterns.append(p)
        before.append((support, touched))
        support = _grow(support, single, touched)
        touched |= single.mask
        last.update({q: len(steps) - 1 for q in ins.qubits})
    return LoweredCircuit(circuit, steps, patterns, notes)


# ------------------------------------------------------------------ registers that fall apart
class SeparableState:
    """A state as a product over groups of qubits that no gate connects. Storage is the sum over groups, not the product.

    ``probability``, ``marginal`` and ``sample`` never list the full state, so 500 qubits in equal superposition are fine.
    """

    def __init__(self, circuit: CircuitIR, parameters: Any = None, *, max_group: int = 18, max_support: int = 1 << 18):
        parent = list(range(circuit.n_qubits))

        def root(q: int) -> int:
            while parent[q] != q:
                parent[q] = parent[parent[q]]
                q = parent[q]
            return q

        for ins in circuit.instructions:
            if ins.is_gate:
                for q in ins.qubits[1:]:
                    parent[root(q)] = root(ins.qubits[0])
        groups: dict[int, list[int]] = {}
        for q in range(circuit.n_qubits):
            groups.setdefault(root(q), []).append(q)
        self.n_qubits, self.groups, self._states = circuit.n_qubits, sorted(groups.values()), []
        whole = lower(circuit)  # checks the instructions of the full circuit
        values = whole._values(parameters)
        inside = {q: (g, i) for g, qs in enumerate(self.groups) for i, q in enumerate(qs)}
        parts = [CircuitIR(len(qs)) for qs in self.groups]
        for ins in circuit.instructions:
            if ins.is_gate:
                g = inside[ins.qubits[0]][0]
                parts[g].instructions.append(replace(_bound(ins, values), qubits=tuple(inside[q][1] for q in ins.qubits)))
        self.stored = 0
        for qs, part in zip(self.groups, parts):
            program = lower(part)
            most = program.forecast()["max_support"]
            if most > 1 << max_group and most > max_support:
                raise ResourceLimitExceeded(f"a group of {len(qs)} connected qubits may need {most} amplitudes")
            s, _ = program.run(max_support=max_support)
            keys = sorted(s)
            self._states.append((keys, np.array([s[k] for k in keys])))
            self.stored += len(keys)

    def probability(self, bits: str) -> float:
        """Probability of one outcome; the first letter belongs to qubit 0."""
        if len(bits) != self.n_qubits or set(bits) - {"0", "1"}:
            raise ValidationError(f"{self.n_qubits} letters 0 or 1 are needed")
        out = 1.0
        for qs, (keys, amps) in zip(self.groups, self._states):
            k = sum(int(bits[q]) << i for i, q in enumerate(qs))
            out *= abs(amps[keys.index(k)]) ** 2 if k in keys else 0.0
        return float(out)

    def marginal(self, qubit: int) -> float:
        """Probability that a qubit is measured as 1."""
        for qs, (keys, amps) in zip(self.groups, self._states):
            if qubit in qs:
                i = qs.index(qubit)
                return float(sum(abs(a) ** 2 for k, a in zip(keys, amps) if k >> i & 1))
        raise ValidationError("the qubit is not in the register")

    def sample(self, shots: int, *, seed: int = 0) -> np.ndarray:
        """Measured bits, one row per shot and one column per qubit."""
        if type(shots) is not int or not 1 <= shots <= 10_000_000 // self.n_qubits + 1:
            raise ResourceLimitExceeded("too many shots for one call")
        rng = np.random.default_rng(seed)
        out = np.zeros((shots, self.n_qubits), dtype=np.uint8)
        for qs, (keys, amps) in zip(self.groups, self._states):
            p = np.abs(amps) ** 2
            pick = rng.choice(len(keys), size=shots, p=p / p.sum())
            table = np.array([[k >> i & 1 for i in range(len(qs))] for k in keys], dtype=np.uint8)
            out[:, qs] = table[pick]
        return out


__all__ = ["LoweredCircuit", "SeparableState", "Step", "Trace", "lower"]
