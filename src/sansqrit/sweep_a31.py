"""One circuit for many parameter values, and an account of everything a quantum calculation costs.

    s = compiled_sweep(circuit)                 # prepared once, then kept
    s.expectations(rows, {0: "Z"})              # one number for each row
    sweep_study()                               # one by one, first use, later uses: seconds and largest difference

    account(row, body, {0: "Z"}, precision=.05, timing=Timing(...))["table"]

``account`` counts what comparisons often leave out: loading the numbers into the state, the shots for the wanted precision, resetting
and reading the qubits, and the classical work that turns results into an answer.
"""
from __future__ import annotations

import functools
import itertools
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from .cache_a31 import WorkCache
from .errors import ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR
from .quantum.parameters import Parameter, ParameterExpression


@functools.lru_cache(maxsize=256)
def _waves(name: str, parameters: int, wires: int) -> tuple[np.ndarray, np.ndarray]:
    """A gate matrix as a sum of fixed matrices times exp(i k·θ / 2) with whole numbers k from -2 to 2 for every angle."""
    from .quantum.matrices import gate_matrix
    grid = 4 * math.pi * np.arange(5) / 5
    samples = np.stack([np.asarray(gate_matrix(name, tuple(float(grid[k]) for k in at), wires), complex) for at in itertools.product(range(5), repeat=parameters)])
    d = samples.shape[-1]
    parts = np.fft.fftn(samples.reshape((5,) * parameters + (d, d)), axes=range(parameters)) / 5 ** parameters
    keep = np.argwhere(np.abs(parts).max(axis=(-2, -1)) > 1e-13)
    return np.where(keep > 2, keep - 5, keep).astype(float), parts[tuple(keep.T)]


def batch_matrices(name: str, angles: np.ndarray, wires: int) -> np.ndarray:
    """The matrices of one gate for all rows of ``angles`` together."""
    k, parts = _waves(name, angles.shape[1], wires)
    return np.tensordot(np.exp(0.5j * (angles @ k.T)), parts, 1)


def _places(n: int, qubits: Sequence[int]) -> np.ndarray:
    """Index of every amplitude, one row for each value of the gate's qubits; the first qubit is the highest bit."""
    rest = [q for q in range(n) if q not in qubits]
    low = np.zeros(1 << len(rest), np.int64)
    for j, q in enumerate(rest):
        low |= (np.arange(len(low)) >> j & 1) << q
    high = np.zeros(1 << len(qubits), np.int64)
    for j, q in enumerate(reversed(qubits)):
        high |= (np.arange(len(high)) >> j & 1) << q
    return high[:, None] | low


@functools.lru_cache(maxsize=4096)
def _views(n: int, qubits: tuple[int, ...]) -> list[tuple[Any, ...]]:
    out = []
    for bits in itertools.product((0, 1), repeat=len(qubits)):
        at: list[Any] = [slice(None)] * n
        for q, bit in zip(qubits, bits):
            at[n - 1 - q] = bit
        out.append((*at, slice(None)))
    return out


class Sweep:
    """Fixed gates are multiplied together once, up to ``fuse`` qubits; gates with parameters are calculated for all rows in one go."""

    def __init__(self, circuit: Any, *, fuse: int = 3, max_bytes: int = 256 << 20, max_qubits: int = 20):
        from .interop import as_ir
        from .quantum.simulator import instruction_matrix
        c = as_ir(circuit)
        if any(not i.is_gate and i.name != "barrier" or i.condition is not None for i in c):
            raise ValidationError("a sweep needs a circuit of gates; measurements and conditions are not possible")
        if c.n_qubits > max_qubits:
            raise ResourceLimitExceeded(f"{c.n_qubits} qubits, {max_qubits} are allowed")
        if type(fuse) is not int or not 1 <= fuse <= 6 or type(max_bytes) is not int or max_bytes < 32 << c.n_qubits:
            raise ValidationError("fuse is from 1 to 6, and max_bytes must hold two states")
        start = time.perf_counter()
        self.n_qubits, self.max_bytes, self.global_phase = c.n_qubits, max_bytes, c.global_phase
        self.parameters = sorted(c.parameters, key=lambda p: p.name)
        steps: list[list[Any]] = []  # [qubits, matrix or None, name, parameters]
        for i in c:
            if not i.is_gate:
                continue
            q = tuple(i.qubits)
            free = any(isinstance(p, ParameterExpression) and p.parameters for p in i.params)
            m = None if free else np.asarray(instruction_matrix(i), complex)
            if m is not None:
                j = next((j for j in range(len(steps) - 1, -1, -1) if set(steps[j][0]) & set(q)), None)
                if j is not None and steps[j][1] is not None:
                    both = tuple(dict.fromkeys(steps[j][0] + q))
                    if len(both) <= max(fuse, len(q), len(steps[j][0])):
                        steps[j] = [both, _widen(m, q, both) @ _widen(steps[j][1], steps[j][0], both), "", ()]
                        continue
            steps.append([q, m, i.name, tuple(i.params)])
        self.steps = [tuple(x) for x in steps]
        self.gates = sum(i.is_gate for i in c)
        self.prepare_seconds = time.perf_counter() - start

    def _rows(self, rows: Any) -> np.ndarray:
        names = [p.name for p in self.parameters]
        if isinstance(rows, np.ndarray) or rows and not isinstance(rows[0], Mapping):
            v = np.atleast_2d(np.asarray(rows, float))
        else:
            table = []
            for r in rows:
                r = {(k.name if isinstance(k, Parameter) else k): x for k, x in r.items()}
                if set(r) != set(names):
                    raise ValidationError(f"each row must name the parameters {names}")
                table.append([float(r[k]) for k in names])
            v = np.array(table, float).reshape(len(table), len(names))
        if v.ndim != 2 or v.shape[1] != len(names) or not len(v) or not np.isfinite(v).all():
            raise ValidationError(f"each row needs a finite number for {names}")
        return v

    def _groups(self, rows: Any) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        from .planner_a31 import enter
        v, step = self._rows(rows), max(1, self.max_bytes // (32 << self.n_qubits))
        for a in range(0, len(v), step):
            part = v[a:a + step]
            enter("dense", self.n_qubits, bytes_needed=len(part) * 16 << self.n_qubits)
            yield part, self._run(part)

    def _run(self, v: np.ndarray) -> np.ndarray:
        """Few rows at a time, so that they stay in the processor's cache; the numbers of all rows for one amplitude lie together."""
        few = max(1, (1 << 16) >> self.n_qubits)
        if len(v) > few:
            return np.concatenate([self._run(v[a:a + few]) for a in range(0, len(v), few)])
        s = np.zeros((1 << self.n_qubits, len(v)), complex)
        s[0] = np.exp(1j * self.global_phase)
        column = {p: v[:, j] for j, p in enumerate(self.parameters)}
        t = s.reshape((2,) * self.n_qubits + (len(v),))
        for q, m, name, params in self.steps:
            parts = [t[at] for at in _views(self.n_qubits, q)]  # views of the state, one for each value of the gate's qubits
            if m is not None:
                old = np.stack(parts)
                for x, y in zip(parts, (m @ old.reshape(len(parts), -1)).reshape(old.shape)):
                    x[...] = y
                continue
            m = batch_matrices(name, np.stack([_column(p, column, len(v)) for p in params], 1), len(q))
            uses = [[j for j in range(len(parts)) if m[:, i, j].any()] for i in range(len(parts))]
            old = {j: parts[j].copy() for i, js in enumerate(uses) for j in js if js != [i]}
            for i, (x, js) in enumerate(zip(parts, uses)):
                if js == [i]:
                    if not (m[:, i, i] == 1).all():
                        x *= m[:, i, i]
                    continue
                np.multiply(old[js[0]], m[:, i, js[0]], out=x)
                for j in js[1:]:
                    x += old[j] * m[:, i, j]
        return s.T

    def states(self, rows: Any) -> np.ndarray:
        """All final states, one row each."""
        v = self._rows(rows)
        if 32 * len(v) << self.n_qubits > self.max_bytes:
            raise ResourceLimitExceeded(f"{len(v)} states need more than {self.max_bytes:,} bytes; ask for expectations, or for fewer rows")
        return self._run(v)

    def expectations(self, rows: Any, observable: Any) -> np.ndarray:
        """Exact expectation values. Rows are calculated in groups that fit into ``max_bytes``."""
        from .qnode_a31 import _apply, _paulis
        o = _paulis(observable, self.n_qubits)
        out = []
        for _, s in self._groups(rows):
            if all(set(word) <= {"I", "Z"} for word in o.terms):
                diagonal = _apply(o, np.ones(1 << self.n_qubits, complex)).real
                out.append((s.real ** 2 + s.imag ** 2) @ diagonal)
            else:
                out.append(np.array([np.vdot(x, _apply(o, x)).real for x in s]))
        return np.concatenate(out)

    def counts(self, rows: Any, shots: int, *, seed: int | None = None) -> list[dict[str, int]]:
        if type(shots) is not int or shots < 1:
            raise ValidationError("a positive number of shots is needed")
        out, streams = [], np.random.SeedSequence(seed).spawn(len(self._rows(rows)))  # a row's results do not depend on the group it is in
        for _, s in self._groups(rows):
            for x in s:
                p = np.abs(x) ** 2
                drawn = np.random.default_rng(streams[len(out)]).multinomial(shots, p / p.sum())
                out.append({format(int(k), f"0{self.n_qubits}b"): int(drawn[k]) for k in np.flatnonzero(drawn)})
        return out


def _column(p: Any, column: Mapping[Any, np.ndarray], rows: int) -> np.ndarray:
    if isinstance(p, Parameter):
        return column[p]
    if isinstance(p, ParameterExpression) and p.parameters:
        used = list(p.parameters)
        return np.array([float(p.evaluate(dict(zip(used, x)))) for x in zip(*(column[u].tolist() for u in used))])
    return np.full(rows, float(p))


def _widen(m: np.ndarray, qubits: tuple[int, ...], into: tuple[int, ...]) -> np.ndarray:
    if qubits == into:
        return m
    at = _places(len(into), [len(into) - 1 - into.index(q) for q in qubits])
    out = np.zeros((1 << len(into),) * 2, complex)
    out[at[:, None, :], at[None, :, :]] = m[:, :, None]
    return out


_kept = WorkCache(max_entries=64, max_bytes=64 << 20, policy="recent")


def compiled_sweep(circuit: Any, *, cache: WorkCache | None = None, **options: Any) -> Sweep:
    """The prepared circuit, from the cache if the same circuit with the same options was prepared before."""
    from .compiler_a10 import digest
    from .interop import as_ir
    c = as_ir(circuit)
    return (_kept if cache is None else cache).get(("sweep", digest(c), tuple(p.name for p in sorted(c.parameters, key=lambda p: p.name)), tuple(sorted(options.items()))), lambda: Sweep(c, **options), tags=("sweep",))


def sweep_study(*, qubits: Sequence[int] = (4, 8, 12), rows: int = 100, layers: int = 3, seed: int = 0) -> list[dict[str, Any]]:
    """Every row bound and simulated alone, the first sweep with preparation, and the same sweep again."""
    from .compiler_a10 import digest  # noqa: F401 - loaded before the clock starts
    from .qnode_a31 import _apply, _paulis
    rng, out = np.random.default_rng(seed), []
    for n in qubits:
        c, p = CircuitIR(n), [Parameter(f"w{k}") for k in range(2 * layers)]
        for k in range(layers):
            for q in range(n):
                c.h(q).append("Ry", [q], [p[2 * k] * (q + 1)])
            for q in range(n - 1):
                c.append("RZZ", [q, q + 1], [p[2 * k + 1]]).cx(q, q + 1).append("T", [q])
        v = rng.uniform(-2, 2, (rows, len(p)))
        o = _paulis({0: "Z", n - 1: "X"}, n)
        names = sorted(p, key=lambda x: x.name)
        start = time.perf_counter()
        want = []
        for r in v:
            psi = c.bind(dict(zip(names, r.tolist()))).statevector()
            want.append(np.vdot(psi, _apply(o, psi)).real)
        alone, cache, seconds = time.perf_counter() - start, WorkCache(max_entries=8, policy="recent"), []
        for _ in range(3):
            start = time.perf_counter()
            s = compiled_sweep(c, cache=cache)
            got = s.expectations(v, o)
            seconds.append(time.perf_counter() - start)
        out.append({"qubits": n, "rows": rows, "gates": s.gates, "steps": len(s.steps), "seconds_alone": alone, "seconds_cold": seconds[0], "seconds_warm": min(seconds[1:]), "prepare_seconds": s.prepare_seconds, "cache_hits": cache.stats["hits"],
                    "largest_difference": float(np.abs(got - np.array(want)).max())})
    return out


# ------------------------------------------------------------------ what everything costs
@dataclass(frozen=True)
class Timing:
    """Seconds for one operation of a machine, and the price of a shot if known. ``source`` says where the numbers are from."""

    one_qubit_gate: float
    two_qubit_gate: float
    readout: float
    reset: float
    load_circuit: float = 0.0
    price_per_task: float | None = None
    price_per_shot: float | None = None
    source: str = "assumed"

    def __post_init__(self):
        if any(x is not None and (not math.isfinite(x) or x < 0) for k, x in asdict(self).items() if k != "source"):
            raise ValidationError("times and prices cannot be negative")


def _layers(c: CircuitIR) -> dict[str, float]:
    """Gates after rewriting with CNOT, and the time-critical path split into one- and two-qubit steps."""
    from .synthesis_a22 import lower_to_cnot
    low = lower_to_cnot(c)
    ends = [(0, 0)] * c.n_qubits  # one- and two-qubit steps on the longest way to each qubit, two-qubit steps weigh most
    one = two = 0
    for i in low:
        if not i.is_gate:
            continue
        a, b = max((ends[q] for q in i.qubits), key=lambda e: (e[1], e[0]))
        pair = len(i.qubits) > 1
        one, two = one + (not pair), two + pair
        for q in i.qubits:
            ends[q] = (a + (not pair), b + pair)
    a, b = max(ends, key=lambda e: (e[1], e[0]))
    return {"one_qubit_gates": one, "two_qubit_gates": two, "one_qubit_steps": a, "two_qubit_steps": b}


def account(values: Sequence[float], body: Any, want: Any = "probabilities", *, precision: float, timing: Timing, failure_probability: float = 0.05, encoding: str | None = None, seed: int = 0, check: bool = True) -> dict[str, Any]:
    """Cost of loading ``values``, running ``body`` and reading ``want`` with the given precision.

    ``want`` is an observable (a ``PauliSum`` or ``{0: "Z"}``), or "probabilities" for all outcomes. With ``check`` the experiment is
    simulated with exactly the shots of the account, and the reached error is reported next to the promised one.
    """
    from .datasets_a26 import choose_encoding
    from .interop import as_ir
    from .qnode_a31 import _paulis
    body = as_ir(body)
    offer = choose_encoding(values, max_qubits=min(12, body.n_qubits))  # only what fits the body
    name = encoding or offer["choice"]
    if name not in offer["options"]:
        raise ValidationError(f"the encoding {name} is not possible: {offer['refused'].get(name, 'unknown name')}")
    load = offer["options"][name]["circuit"]
    n = max(load.n_qubits, body.n_qubits)
    if load.n_qubits > body.n_qubits:
        raise ValidationError(f"the {name} encoding needs {load.n_qubits} qubits, the body has {body.n_qubits}")
    if n > 12:
        raise ResourceLimitExceeded("at most 12 qubits")
    if not precision > 0 or not 0 < failure_probability < 1 or not math.isfinite(precision):
        raise ValidationError("a positive precision and a failure probability between 0 and 1 are needed")
    if not body.is_bound() or any(not i.is_gate and i.name != "barrier" for i in body):
        raise ValidationError("the body is a circuit of gates with numbers for all angles")
    if isinstance(want, str):
        if want != "probabilities":
            raise ValidationError('want is an observable or "probabilities"')
        groups: list[Any] = [None]
        shots = math.ceil(math.log(2 ** (n + 1) / failure_probability) / (2 * precision ** 2))  # Hoeffding for each outcome, all together
    else:
        o = _paulis(want, n)
        groups = [{w: o.terms[w] for w in g if set(w) != {"I"}} for g in o.qubitwise_commuting_groups()]
        groups = [g for g in groups if g]
        if not groups:
            raise ValidationError("the observable is a constant")
        # the mean of all groups together stays within the precision (Hoeffding for the sum of independent results)
        width = [2 * sum(map(abs, g.values())) for g in groups]
        shots = math.ceil(math.log(2 / failure_probability) * sum(w * w for w in width) / (2 * precision ** 2))
    if shots * len(groups) > 10 ** 9:
        raise ResourceLimitExceeded(f"{shots * len(groups):,} shots would be needed")
    turn = CircuitIR(n)  # the largest change of basis before reading
    for q in range(n):
        if any(g and any(w[n - 1 - q] in "XY" for w in g) for g in groups):
            turn.append("H", [q])
    parts = {"load the numbers": _layers(load), "calculate": _layers(body), "turn before reading": _layers(turn)}
    total = shots * len(groups)
    table, sum_seconds = [], 0.0

    def line(what: str, seconds: float, **more: Any) -> None:
        nonlocal sum_seconds
        sum_seconds += seconds
        table.append({"part": what, "seconds": seconds, **more})
    line("send the circuits", timing.load_circuit * len(groups), circuits=len(groups))
    for what, x in parts.items():
        line(what, total * (x["one_qubit_steps"] * timing.one_qubit_gate + x["two_qubit_steps"] * timing.two_qubit_gate), **x)
    line("read the qubits", total * timing.readout, results=total * n)
    line("reset", total * timing.reset)
    whole = CircuitIR(n)
    for i in [*load.instructions, *body.instructions]:
        whole.append(i.name, i.qubits, i.params, matrix=i.matrix)
    start = time.perf_counter()
    psi = whole.statevector()
    probabilities = np.abs(psi) ** 2
    exact = probabilities if groups == [None] else o.expectation(psi)
    direct = time.perf_counter() - start
    reached = None
    if check:
        rng, seen = np.random.default_rng(seed), []
        for g in groups:
            seen.append(rng.multinomial(shots, _turned(psi, n, g)))
        start = time.perf_counter()
        if groups == [None]:
            answer = seen[0] / shots
        else:
            answer = o.terms.get("I" * n, 0.0) + sum(f * (seen[k] @ _signs(w, n)) / shots for k, g in enumerate(groups) for w, f in g.items())
        line("put the answer together", time.perf_counter() - start, measured=True)
        reached = float(np.abs(answer - exact).max())
    for x in table:
        x["share"] = x["seconds"] / sum_seconds if sum_seconds else 0.0
    price = None if timing.price_per_shot is None or timing.price_per_task is None else len(groups) * timing.price_per_task + total * timing.price_per_shot
    return {"encoding": name, "qubits": n, "settings": len(groups), "shots_per_setting": shots, "shots": total, "precision": precision, "table": table, "seconds": sum_seconds, "price": price, "seconds_simulated_directly": direct,
            "reached_error": reached, "note": offer["options"][name]["note"], "timing": asdict(timing)}


def _signs(word: str, n: int) -> np.ndarray:
    out = np.ones(1 << n)
    for q in range(n):
        if word[n - 1 - q] != "I":
            out *= 1 - 2 * (np.arange(1 << n) >> q & 1)
    return out


def _turned(psi: np.ndarray, n: int, group: Mapping[str, float] | None) -> np.ndarray:
    from .quantum.matrices import gate_matrix
    from .quantum.simulator import apply_matrix
    for q in range(n) if group else ():
        kinds = {w[n - 1 - q] for w in group} - {"I", "Z"}
        if "Y" in kinds:
            psi = apply_matrix(psi, n, np.asarray(gate_matrix("Sdg", (), 1)), (q,))
        if kinds:
            psi = apply_matrix(psi, n, np.asarray(gate_matrix("H", (), 1)), (q,))
    p = np.abs(psi) ** 2
    return p / p.sum()


__all__ = ["batch_matrices", "Sweep", "compiled_sweep", "sweep_study", "Timing", "account"]
