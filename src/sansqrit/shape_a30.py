"""Compilation that uses the shape of a circuit: ansatz circuits, sparse states and tensor trains.

    pauli_circuit(terms, 8)              # a product of exponentials of Pauli words with few CNOT gates
    ansatz_compile(circuit)              # the same state from |0...0> with fewer gates; parameters stay free
    pack_support(circuit)                # same circuit, other order: fewer amplitudes at a time in a sparse simulation
    line_order(circuit)                  # an order of the qubits that keeps the bonds of a tensor train small
"""
from __future__ import annotations

import math
import time
from typing import Any, Iterable, Sequence

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from .quantum.circuit_ir import INSTRUCTION_SET, CircuitIR
from .quantum.parameters import ParameterExpression
from .rewrite_a30 import _build, _generic, _small, dependencies, rewrite
from .synthesis_a22 import CliffordTableau, synthesize_clifford

# ------------------------------------------------------------------ products of exponentials of Pauli words
_TO_Z = {"Z": (), "X": ("H",), "Y": ("Sdg", "H")}  # gates that turn a Pauli operator into Z
_BACK = {"H": "H", "S": "Sdg", "Sdg": "S"}


def _rows(words: Sequence[str], n: int) -> CliffordTableau:
    """Pauli words as rows that the Clifford rules of a tableau act on. Character k of a word belongs to qubit k."""
    t = CliffordTableau.__new__(CliffordTableau)
    t.n = n
    letters = np.array([list(w) for w in words]).reshape(len(words), n)
    t.x, t.z, t.sign = np.isin(letters, ("X", "Y")), np.isin(letters, ("Z", "Y")), np.zeros(len(words), bool)
    return t


def _same_angle(a, b):
    return a + b if not isinstance(b, ParameterExpression) or isinstance(a, ParameterExpression) else b + a


def pauli_circuit(terms: Iterable[tuple[str, Any]], n_qubits: int, *, window: int = 40, verify: bool | None = None) -> tuple[CircuitIR, dict[str, Any]]:
    """Circuit for exp(-i t1/2 P1), then exp(-i t2/2 P2) and so on. Angles may be parameters. As in ``PauliSum``, the last letter
    of a word belongs to qubit 0.

    Words that commute may change places, nothing else is reordered, so the result is exact (up to a global phase above 12
    qubits). Words are made shorter by CNOT gates that stay in the circuit as a change of frame. Each gate is chosen so that it
    also shortens the words that follow, and one Clifford circuit at the end undoes the frame.
    """
    start, items = time.perf_counter(), []
    if type(n_qubits) is not int or not 1 <= n_qubits <= 500 or type(window) is not int or not 1 <= window <= 10_000:
        raise ValidationError("give 1 to 500 qubits and a window from 1 to 10000 words")
    phase = 0.0
    for word, angle in terms:
        if not isinstance(word, str) or len(word) != n_qubits or set(word) - set("IXYZ"):
            raise ValidationError(f"a word has {n_qubits} letters out of I, X, Y and Z")
        if not isinstance(angle, ParameterExpression) and not math.isfinite(float(angle)):
            raise ValidationError("angles must be finite")
        if set(word) == {"I"}:
            if not isinstance(angle, ParameterExpression):
                phase -= float(angle) / 2
            continue
        items.append((word[::-1], angle))
    if len(items) > 5000:
        raise ResourceLimitExceeded("at most 5000 words")
    out = CircuitIR(n_qubits, global_phase=phase)
    if not items:
        return out, {"words": 0, "joined": 0, "cnots": 0, "verified": True, "seconds": 0.0}
    t = _rows([w for w, _ in items], n_qubits)
    x, z = t.x.astype(np.int32), t.z.astype(np.int32)
    clash = ((x @ z.T + z @ x.T) & 1).astype(bool)
    angles, alive, joined = [a for _, a in items], np.ones(len(items), bool), 0
    last: dict[str, int] = {}
    for j, (word, _) in enumerate(items):  # the same word twice with nothing in between that objects: one rotation
        i = last.get(word)
        if i is not None and not (clash[j, i + 1:j] & alive[i + 1:j]).any():
            angles[i], alive[j], joined = _same_angle(angles[i], angles[j]), False, joined + 1
        else:
            last[word] = j
    waiting = np.array([(clash[j, :j] & alive[:j]).sum() for j in range(len(items))])
    frame = CircuitIR(n_qubits)

    def gate(name: str, *q: int) -> None:
        t.apply(name, q)
        frame.append(name, q)
        out.append(name, q)

    while alive.any():
        front = np.flatnonzero(alive & (waiting == 0))
        weight = (t.x[front] | t.z[front]).sum(1)
        ready = front[weight == 1]
        if len(ready):
            for k in ready:
                q = int(np.flatnonzero(t.x[k] | t.z[k])[0])
                name = "Ry" if t.x[k, q] and t.z[k, q] else "Rx" if t.x[k, q] else "Rz"
                out.append(name, [q], [angles[k] * -1 if t.sign[k] else angles[k]])
                alive[k] = False
                waiting[k + 1:] -= clash[k, k + 1:]
            continue
        near = np.flatnonzero(alive)[:window]
        value = 0.8 ** np.minimum(waiting[near], 30)
        best = None
        for k in front[weight == weight.min()][:4]:
            wires = np.flatnonzero(t.x[k] | t.z[k])
            pairs = [(int(a), int(b)) for i, a in enumerate(wires) for b in wires[i + 1:]]
            for a, b in pairs[:200]:
                pa, pb = (int(t.x[k, a]), int(t.z[k, a])), (int(t.x[k, b]), int(t.z[k, b]))
                for one, other, keep in ((a, b, pb), (b, a, pa)):
                    mine = pa if one == a else pb
                    for p in ((1, 0), (0, 1), (1, 1)):
                        if p == mine:
                            continue  # P must anticommute with the letter on its wire, then the letter on the other wire vanishes
                        xa, za, xb, zb = t.x[near, one], t.z[near, one], t.x[near, other], t.z[near, other]
                        flip_b, flip_a = (xa & bool(p[1])) ^ (za & bool(p[0])), (xb & bool(keep[1])) ^ (zb & bool(keep[0]))
                        before = (xa | za).astype(int) + (xb | zb)
                        after = ((xa ^ (flip_a & bool(p[0]))) | (za ^ (flip_a & bool(p[1])))).astype(int) + ((xb ^ (flip_b & bool(keep[0]))) | (zb ^ (flip_b & bool(keep[1]))))
                        score = (float(((after - before) * value).sum()), one, other, p, keep)
                        if best is None or score < best:
                            best = score
        _, a, b, p, q = best
        letter = {(1, 0): "X", (0, 1): "Z", (1, 1): "Y"}
        left, right = _TO_Z[letter[p]], (*_TO_Z[letter[q]], "H")  # CNOT acts with Z on its control and X on its target
        for g in left:
            gate(g, a)
        for g in right:
            gate(g, b)
        gate("CNOT", a, b)
        for g in reversed(left):
            gate(_BACK[g], a)
        for g in reversed(right):
            gate(_BACK[g], b)
    undo = frame.inverse()
    if len(undo):
        short, _ = synthesize_clifford(undo)
        tidy = rewrite(undo, verify=False)[0]
        undo = min((short, tidy), key=lambda c: (c.count_ops().get("CNOT", 0) + c.count_ops().get("CZ", 0) + 3 * c.count_ops().get("SWAP", 0), len(c)))
        for i in undo:
            out.append(i.name, i.qubits, i.params)
        out.global_phase += undo.global_phase
    out, _ = rewrite(out, verify=False)
    checked = None
    if n_qubits <= 12:
        known = {q: 0.3 + 0.17 * k for k, q in enumerate(out.parameters)}
        mine, want = out.bind(known) if known else out, _reference(items, n_qubits, known, phase)
        got = mine.statevector()
        k = np.vdot(got, want)
        if abs(abs(k) - 1) > 1e-7:
            raise VerificationError("the circuit does not carry out the product; nothing was returned")
        if not known:
            out.global_phase += float(np.angle(k))
        checked = _check(items, n_qubits, out, known) if verify or verify is None and n_qubits <= 6 else None
        if checked is False:
            raise VerificationError("the circuit does not carry out the product; nothing was returned")
    elif verify:
        raise ResourceLimitExceeded("verification needs at most 12 qubits")
    ops = out.count_ops()
    return out, {"words": len(items), "joined": joined, "cnots": sum(v for g, v in ops.items() if INSTRUCTION_SET.get(g, (1,))[0] == 2), "gates": len(out), "depth": out.depth(), "verified": checked, "seconds": time.perf_counter() - start}


def _word_action(word: str, n: int):
    x = sum(1 << q for q, p in enumerate(word) if p in "XY")
    z = sum(1 << q for q, p in enumerate(word) if p in "ZY")
    index = np.arange(1 << n)
    odd = np.zeros(1 << n, dtype=np.int64)
    v = index & z
    while v.any():
        odd ^= v & 1
        v = v >> 1
    return index ^ x, 1j ** word.count("Y") * (1 - 2 * odd[index ^ x])


def _reference(items, n: int, known, phase: float, start: np.ndarray | None = None) -> np.ndarray:
    """The product applied to |0...0>, or to the columns of ``start``, word by word."""
    v = np.zeros((1 << n, 1), complex) if start is None else start.astype(complex)
    if start is None:
        v[0] = 1
    for word, angle in items:
        a = angle.evaluate(known) if isinstance(angle, ParameterExpression) else float(angle)
        source, sign = _word_action(word, n)
        v = math.cos(a / 2) * v - 1j * math.sin(a / 2) * sign[:, None] * v[source]
    v = v * np.exp(1j * phase)
    return v[:, 0] if start is None else v


def _check(items, n: int, out: CircuitIR, known) -> bool:
    """All columns for small circuits; a random state would also do, but the matrix is exact."""
    c = out.bind(known) if known else out
    want, got = _reference(items, n, known, 0.0, np.eye(1 << n)), c.unitary_matrix()
    k = np.vdot(got, want) / len(got)
    return bool(abs(abs(k) - 1) < 1e-7 and np.abs(want - k * got).max() < 1e-6)


def ladder_circuit(terms: Iterable[tuple[str, Any]], n_qubits: int) -> CircuitIR:
    """The textbook form, for comparison: for each word a chain of CNOT gates, one rotation and the chain back."""
    out = CircuitIR(n_qubits)
    for text, angle in terms:
        word = text[::-1]
        wires = [q for q, p in enumerate(word) if p != "I"]
        if not wires:
            continue
        for q in wires:
            for g in _TO_Z[word[q]]:
                out.append(g, [q])
        for a, b in zip(wires, wires[1:]):
            out.cx(a, b)
        out.append("Rz", [wires[-1]], [angle])
        for a, b in list(zip(wires, wires[1:]))[::-1]:
            out.cx(a, b)
        for q in wires:
            for g in reversed(_TO_Z[word[q]]):
                out.append(_BACK[g], [q])
    return out


# ------------------------------------------------------------------ circuits that start in |0...0>
_PHASES = {"Z", "S", "Sdg", "T", "Tdg", "Rz", "Phase", "U1", "I"}
_CONTROLLED = {"CNOT": "X", "CY": "Y", "CH": "H", "CSX": "SX", "CRx": "Rx", "CRy": "Ry", "CRz": "Rz"}


def constant_start(circuit: CircuitIR) -> tuple[CircuitIR, dict[str, Any]]:
    """Remove what has no effect because every qubit starts in |0>. The final state is the same up to a global phase."""
    out, known, removed, simpler = CircuitIR(circuit.n_qubits, circuit.n_clbits, name=circuit.name, metadata=dict(circuit.metadata), global_phase=circuit.global_phase), {q: 0 for q in range(circuit.n_qubits)}, 0, 0

    def put(name, qubits, params=()):
        out.append(name, qubits, params)

    for i in circuit:
        q, vals = i.qubits, [known.get(x) for x in i.qubits]
        if i.name == "barrier" or i.name == "measure":
            out.append(i.name, q, i.params, clbits=i.clbits, condition=i.condition)
            continue
        if i.name == "reset":
            if vals[0] == 0 and i.condition is None:
                removed += 1
                continue
            out.append(i.name, q, condition=i.condition)
            known[q[0]] = 0 if i.condition is None else None
            continue
        if i.condition is not None or i.matrix is not None or i.label is not None:
            out.append(i.name, q, i.params, clbits=i.clbits, condition=i.condition, matrix=i.matrix, label=i.label)
            for x in q:
                known[x] = None
            continue
        if i.name in _PHASES and vals[0] is not None or i.name in {"CZ", "CP", "CCZ", "MCZ", "RZZ"} and all(v is not None for v in vals) or i.name in {"CZ", "CP", "CCZ", "MCZ"} and 0 in vals:
            removed += 1
            continue
        if i.name in _CONTROLLED and vals[0] is not None:
            if vals[0] == 0:
                removed += 1
                continue
            simpler += 1
            put(_CONTROLLED[i.name], q[1:], i.params)
            known[q[1]] = 1 - vals[1] if i.name in {"CNOT", "CY"} and vals[1] is not None else vals[1] if i.name == "CRz" else None
            continue
        if i.name in {"CZ", "CP"} and 1 in vals:
            simpler += 1
            other = q[0] if vals[1] == 1 else q[1]
            put("Z" if i.name == "CZ" else "Phase", [other], i.params)
            continue
        if i.name == "RZZ" and any(v is not None for v in vals):
            simpler += 1
            other, v = (q[1], vals[0]) if vals[0] is not None else (q[0], vals[1])
            put("Rz", [other], [i.params[0] * (-1 if v else 1)])
            continue
        if i.name in {"Toffoli", "MCX"} and any(v is not None for v in vals[:-1]):
            if 0 in vals[:-1]:
                removed += 1
                continue
            controls = [x for x, v in zip(q[:-1], vals) if v is None]
            simpler += 1
            put("X" if not controls else "CNOT" if len(controls) == 1 else "Toffoli" if len(controls) == 2 else "MCX", [*controls, q[-1]])
            known[q[-1]] = 1 - vals[-1] if not controls and vals[-1] is not None else None
            continue
        out.append(i.name, q, i.params)
        if i.name in {"X", "Y"}:
            known[q[0]] = None if vals[0] is None else 1 - vals[0]
        elif i.name in {"SWAP", "iSWAP"}:
            known[q[0]], known[q[1]] = vals[1], vals[0]
        elif i.name in {"RZZ", "CRz", "Fredkin"} or i.name in _PHASES or i.name in {"CZ", "CP", "CCZ", "MCZ"}:
            if i.name == "Fredkin":
                known[q[1]] = known[q[2]] = None if vals[1] != vals[2] or vals[1] is None else vals[1]
        else:
            for x in q if i.name not in _CONTROLLED and i.name not in {"Toffoli", "MCX"} else q[-1:]:
                known[x] = None
    return out, {"removed": removed, "simplified": simpler}


def ansatz_compile(circuit: CircuitIR, *, prices=None, seconds: float = 60.0) -> tuple[CircuitIR, dict[str, Any]]:
    """Fewer gates for the same state from |0...0>, up to a global phase, for every value of the parameters."""
    report: dict[str, Any] = {"rounds": 0}
    count = lambda c: {"gates": sum(i.is_gate for i in c), "two_qubit_gates": sum(i.is_gate and len(i.qubits) > 1 for i in c), "depth": c.depth(), "parameters": c.num_parameters}
    c, start = circuit, time.perf_counter()
    while report["rounds"] < 10:
        smaller, _ = constant_start(c)
        smaller, _ = rewrite(smaller, prices=prices, seconds=seconds, verify=False)
        report["rounds"] += 1
        same = len(smaller) == len(c)
        c = smaller
        if same:
            break
    return c, {**report, "before": count(circuit), "after": count(c), "seconds": time.perf_counter() - start}


# ------------------------------------------------------------------ sparse states: finish one group of qubits before the next
def _branches(i) -> bool:
    """Can the gate make one basis state into several?"""
    if not i.is_gate:
        return False
    if i.matrix is not None:
        m = np.asarray(i.matrix)
    elif len(i.qubits) > 5:
        return i.name not in {"MCX", "MCZ"}
    else:
        m = _small(i.name, tuple(_generic(p) for p in i.params), tuple(range(len(i.qubits))), len(i.qubits))
    return bool(((np.abs(m) > 1e-12).sum(0) > 1).any())


def pack_support(circuit: CircuitIR, *, max_operations: int = 5000) -> tuple[CircuitIR, dict[str, Any]]:
    """Reorder operations that commute so that few qubits are in superposition at the same time.

    A qubit counts as open from its first gate that can branch until the last such gate, measurement or reset. The next group to
    be finished is always the one that opens the fewest further qubits. The circuit stays exactly equal.
    """
    todo = list(circuit)
    if len(todo) > max_operations:
        raise ResourceLimitExceeded(f"at most {max_operations} operations")
    before, _ = dependencies(todo, circuit.n_qubits)
    branch = [_branches(i) for i in todo]
    end: dict[int, int] = {}
    for k, i in enumerate(todo):
        if branch[k] or i.name in {"measure", "reset"}:
            for q in i.qubits:
                end[q] = k
    done, order, opened = [False] * len(todo), [], set()

    def cone(k: int) -> list[int]:
        found, stack = set(), [k]
        while stack:
            j = stack.pop()
            if j not in found and not done[j]:
                found.add(j)
                stack.extend(before[j])
        return sorted(found)

    def run(k: int) -> None:
        done[k] = True
        order.append(k)
        if branch[k]:
            opened.update(todo[k].qubits)

    def free() -> None:
        """Operations that cannot branch are carried out as soon as possible."""
        for k in range(len(todo)):
            if not done[k] and not branch[k] and all(done[j] for j in before[k]):
                run(k)
    free()
    while pending := [q for q in end if not done[end[q]]]:
        choice = None
        for q in pending:
            work = cone(end[q])
            new = {w for k in work if branch[k] for w in todo[k].qubits} - opened
            score = (len(new), len(work), q)
            if choice is None or score < choice[0]:
                choice = (score, work, q)
        for k in choice[1]:
            run(k)
        opened -= {q for q in end if done[end[q]]}
        free()
    for k in range(len(todo)):
        if not done[k]:
            run(k)
    return _build(circuit, (todo[k] for k in order), circuit.global_phase), {"moved": sum(a != b for a, b in enumerate(order)), "order": order}


def sparse_run(circuit: CircuitIR, *, max_support: int = 1 << 20) -> tuple[dict[int, complex], dict[str, Any]]:
    """Exact state as a table of its amplitudes, and the largest number of amplitudes on the way. Gates only, up to 62 qubits."""
    if circuit.n_qubits > 62:
        raise ResourceLimitExceeded("at most 62 qubits")
    start, index, amp, peak, work = time.perf_counter(), np.zeros(1, np.int64), np.ones(1, complex), 1, 0
    for i in circuit:
        if i.name == "barrier":
            continue
        if not i.is_gate or i.condition is not None:
            raise FeatureNotAvailableError(f"{i.name} is not a gate without condition")
        if len(i.qubits) > 8:
            raise ResourceLimitExceeded("gates on at most 8 qubits")
        m = np.asarray(i.matrix) if i.matrix is not None else _small(i.name, tuple(float(p) for p in i.params), tuple(range(len(i.qubits))), len(i.qubits))
        local, mask = np.zeros(len(index), np.int64), 0
        for k, q in enumerate(i.qubits):
            local |= ((index >> q) & 1) << k
            mask |= 1 << q
        rest = index & ~np.int64(mask)
        parts = []
        for r in range(len(m)):
            f = m[r, local]
            at = np.flatnonzero(np.abs(f) > 1e-14)
            if len(at):
                parts.append((rest[at] | sum(((r >> k) & 1) << q for k, q in enumerate(i.qubits)), f[at] * amp[at]))
        index, amp = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        work += len(index)
        if len(parts) > 1:
            index, inverse = np.unique(index, return_inverse=True)
            amp = np.bincount(inverse, amp.real, len(index)) + 1j * np.bincount(inverse, amp.imag, len(index))
            keep = np.abs(amp) > 1e-13
            index, amp = index[keep], amp[keep]
        peak = max(peak, len(index))
        if peak > max_support:
            raise ResourceLimitExceeded(f"more than {max_support} amplitudes")
    amp = amp * np.exp(1j * circuit.global_phase)
    return dict(zip(index.tolist(), amp.tolist())), {"peak": peak, "final": len(index), "work": work, "seconds": time.perf_counter() - start}


# ------------------------------------------------------------------ tensor trains: neighbours that talk to each other
def _cut_cost(order: Sequence[int], w: np.ndarray) -> float:
    m = w[np.ix_(order, order)]
    n = len(order)
    return sum(2.0 ** min(m[:k, k:].sum(), k, n - k, 40) for k in range(1, n))


def line_order(circuit: CircuitIR, *, rounds: int = 20) -> tuple[list[int], dict[str, Any]]:
    """Order of the qubits on a line in which few two-qubit gates cross any cut. ``order[k]`` is the qubit at place k."""
    n = circuit.n_qubits
    if n > 500:
        raise ResourceLimitExceeded("at most 500 qubits")
    w = np.zeros((n, n))
    for i in circuit:
        if i.is_gate:
            for a in i.qubits:
                for b in i.qubits:
                    if a != b:
                        w[a, b] += 1.0 / (len(i.qubits) - 1)
    same = list(range(n))
    order: list[int] = []
    left = set(range(n))
    while left:  # one connected part after the other, each sorted by the slowest vibration of its graph
        part, stack = set(), [min(left)]
        while stack:
            q = stack.pop()
            if q not in part:
                part.add(q)
                stack.extend(int(x) for x in np.flatnonzero(w[q]) if int(x) not in part)
        left -= part
        qs = sorted(part)
        if len(qs) > 2:
            m = w[np.ix_(qs, qs)]
            v = np.linalg.eigh(np.diag(m.sum(1)) - m)[1][:, 1]
            v = v * (1 if v[int(np.argmax(np.abs(v)))] > 0 else -1)
            qs = [qs[k] for k in np.lexsort((qs, np.round(v, 9)))]
        order += qs
    best = min((order, same), key=lambda o: _cut_cost(o, w))
    cost = _cut_cost(best, w)
    for _ in range(rounds if n <= 60 else 0):
        better = False
        for a in range(n):
            for b in range(n):
                if a != b:
                    trial = list(best)
                    trial.insert(b, trial.pop(a))
                    c = _cut_cost(trial, w)
                    if c < cost * (1 - 1e-12):
                        best, cost, better = trial, c, True
        if not better:
            break
    return best, {"cost": cost, "cost_as_written": _cut_cost(same, w)}


def train_in_order(circuit: CircuitIR, order: Sequence[int] | None = None, **options: Any):
    """Tensor train of the state with the qubits in a better order. Returns the train, the order and a report.

    Bit ``order[k]`` of a basis state of the circuit is bit k of the train.
    """
    from .structures_a29 import Train
    if order is None:
        order, _ = line_order(circuit)
    if sorted(order) != list(range(circuit.n_qubits)):
        raise ValidationError("order must name every qubit once")
    place, moved = {q: k for k, q in enumerate(order)}, CircuitIR(circuit.n_qubits, global_phase=circuit.global_phase)
    for i in circuit:
        moved.append(i.name, [place[q] for q in i.qubits], i.params, matrix=i.matrix)
    train = Train.from_circuit(moved, **options)
    return train, list(order), train.report()


__all__ = ["ansatz_compile", "constant_start", "ladder_circuit", "line_order", "pack_support", "pauli_circuit", "sparse_run", "structure_study", "structured_workloads", "train_in_order"]


def _together(blocks: Sequence[Sequence[tuple]], n: int) -> CircuitIR:
    """Independent blocks, written gate by gate in turn, as a program with vector statements would do."""
    c = CircuitIR(n)
    for k in range(max(map(len, blocks))):
        for b in blocks:
            if k < len(b):
                c.append(*b[k])
    return c


def structured_workloads() -> dict[str, CircuitIR]:
    """Circuits with structure for :func:`structure_study`: adders in the Fourier basis, searches and chains with shuffled wires."""
    def adder(wires, value, add):
        w = len(wires)
        basis = [("X", [q]) for k, q in enumerate(wires) if value >> k & 1]
        fourier = []
        for a in reversed(range(w)):
            fourier.append(("H", [wires[a]]))
            fourier += [("CP", [wires[b], wires[a]], [math.pi / 2 ** (a - b)]) for b in reversed(range(a))]
        turn = [("Phase", [wires[a]], [2 * math.pi * add / 2 ** (a + 1)]) for a in range(w)]
        return basis + fourier + turn + [(g, q, *([[-x for x in p[0]]] if p else [])) for g, q, *p in reversed(fourier)]

    def search(wires, marked):
        flip = [("X", [q]) for k, q in enumerate(wires) if not marked >> k & 1]
        h = [("H", [q]) for q in wires]
        x = [("X", [q]) for q in wires]
        return h + flip + [("MCZ", list(wires))] + flip + h + x + [("MCZ", list(wires))] + x + h

    def chain(n, layers, seed):
        rng = np.random.default_rng(seed)
        name, c = rng.permutation(n).tolist(), CircuitIR(n)
        for _ in range(layers):
            for a in range(n):
                c.append("Rx", [name[a]], [float(rng.uniform(0.2, 1.2))])
            for a in range(n - 1):
                c.append("RZZ", [name[a], name[a + 1]], [float(rng.uniform(0.2, 1.2))])
        return c

    four = [[4 * b + k for k in range(4)] for b in range(4)]
    return {"4 adders of 4 bits": _together([adder(q, 3 * k + 2, 5 * k + 3) for k, q in enumerate(four)], 16),
            "4 searches in 4 bits": _together([search(q, 3 * k + 1) for k, q in enumerate(four)], 16),
            "5 adders of 3 bits": _together([adder([3 * b + k for k in range(3)], b + 1, 2 * b + 1) for b in range(5)], 15),
            "chain of 16, 2 layers": chain(16, 2, 1), "chain of 16, 3 layers": chain(16, 3, 2)}


def structure_study(circuits: dict[str, CircuitIR] | None = None, *, max_bond: int = 256) -> list[dict[str, Any]]:
    """Run each circuit as written, after the general compiler, and in the orders of this module.

    For every form: largest number of amplitudes on the way and time as a table of amplitudes, largest bond and time as a tensor
    train, and the largest difference to the amplitudes of the circuit as written. ``None`` means that a limit was reached.
    """
    from .compiler import compile_circuit
    from .structures_a29 import Train
    rows = []
    for name, c in (structured_workloads() if circuits is None else circuits).items():
        begin = time.perf_counter()
        packed, _ = pack_support(c)
        order, _ = line_order(c)
        prepared = time.perf_counter() - begin
        base, _ = sparse_run(c)
        forms = {"as written": c, "general compiler": compile_circuit(c).circuit, "structure": packed}
        for form, x in forms.items():
            begin = time.perf_counter()
            state, r = sparse_run(x)
            middle = time.perf_counter()
            overlap = sum(np.conj(v) * state.get(k, 0) for k, v in base.items())
            row = {"circuit": name, "form": form, "prepare_seconds": prepared if form == "structure" else 0.0, "gates": sum(i.is_gate for i in x), "peak_amplitudes": r["peak"], "work": r["work"], "sparse_seconds": middle - begin,
                   "overlap": float(abs(overlap)), "bond": None, "train_seconds": None}
            begin = time.perf_counter()
            try:
                train = Train.from_circuit(c, max_bond=max_bond, exact=True) if form == "as written" else train_in_order(x, order if form == "structure" else range(x.n_qubits), max_bond=max_bond, exact=True)[0]
                row["bond"], row["train_seconds"] = train.report()["peak_bond"], time.perf_counter() - begin
            except ResourceLimitExceeded:
                pass
            rows.append(row)
    return rows
