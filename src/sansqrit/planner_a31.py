"""One list of all ways to calculate, and one planner in front of them.

    plan = plan_execution(circuit, "expectation", observable={0: "Z"}, max_bytes=1 << 30)
    print(plan.explain())              # the chosen way, its memory, and why each other way was refused
    execute(circuit, "counts", shots=1000, seed=1).value

``ENGINES`` declares every simulator of this package: what it can do, for which gates, whether it is exact, and how much memory it
needs. Each of them, the engines of version 0.3 too, passes ``enter`` before it allocates a state. ``enter`` refuses engines that are
not declared, sizes above ``memory_budget`` and missing packages, and tells ``trace`` who calculated what.
"""
from __future__ import annotations

import contextvars
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.util import find_spec
from typing import Any, Callable, Iterator, Mapping

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError

TASKS = ("counts", "state", "expectation", "amplitude")


@dataclass(frozen=True)
class Engine:
    """``first_bytes`` is what the start of a calculation on n qubits allocates; ``tasks`` is empty for engines with an interface of their own."""

    name: str
    form: str
    entries: tuple[str, ...]
    first_bytes: Callable[[int], int]
    tasks: tuple[str, ...] = ()
    exact: bool = True
    dynamic: bool = False
    needs: str = ""
    max_qubits: int | None = None


def _none(n: int) -> int:
    return 0


def _vector(n: int) -> int:
    return 16 << n


ENGINES: dict[str, Engine] = {e.name: e for e in (
    # chosen by the planner
    Engine("dense", "vector of all amplitudes", ("quantum.simulator.StatevectorSimulator", "emulator.Emulator"), _vector, TASKS, dynamic=True),
    Engine("basis", "amplitudes that are not zero", ("lower_a27.LoweredCircuit", "emulator.Emulator"), _none, TASKS),
    Engine("stabilizer", "tableau of a Clifford circuit", ("sampler_a29.StabilizerState",), lambda n: n * n, ("counts", "expectation")),
    Engine("factor", "one vector for each connected part", ("factor_backend.FactorState",), lambda n: 64 * n, ("counts",)),
    Engine("diagram", "decision diagram with weights", ("weighted_dd.circuit_state",), _none, ("counts",)),
    Engine("cone", "vector of the qubits that reach the observable", ("tensor_a8.local_expectation",), _none, ("expectation",)),
    Engine("tensors", "contraction of the circuit as a network", ("tensor_a8.selected_amplitude", "tensor_a9.execute", "tensor_a18.TensorSession"), _none, ("amplitude",)),
    Engine("train", "matrix product state with a limit on the error", ("structures_a29.Train",), lambda n: 200 * n, ("counts", "expectation", "amplitude"), exact=False),
    # engines of version 0.3, called by name
    Engine("sparse", "amplitudes that are not zero, in a dictionary", ("engine.QuantumEngine",), _none),
    Engine("tableau", "tableau with measurements", ("stabilizer.StabilizerEngine",), lambda n: n * n),
    Engine("mps", "matrix product state without a limit on the error", ("mps.MPSEngine",), lambda n: 200 * n, exact=False),
    Engine("density", "density matrix, entries that are not zero", ("density.DensityMatrixEngine",), _none),
    Engine("hierarchical", "blocks of up to 10 qubits, then a matrix product state", ("hierarchical.HierarchicalTensorEngine",), lambda n: (n + 9) // 10 * _vector(min(n, 10)), exact=False),
    Engine("gpu", "vector on a graphics card", ("gpu.CuPyStateVectorEngine", "gpu_typed.sample"), _vector, needs="cupy", max_qubits=32),
    Engine("cluster", "amplitudes that are not zero, on several computers", ("cluster.DistributedSparseEngine",), _none),
    # own interfaces
    Engine("noise", "density matrix or random paths with noise", ("noise_a11.exact_noisy", "noise_a14.trajectories", "noise_a15.timed_density", "dynamics_a8.trajectories"), _vector, exact=False),
    Engine("levels", "vector of parts with any number of levels", ("qudit_a8.QuditState",), _none),
    Engine("fermions", "covariance matrix of free fermions", ("fermion_a22.GaussianState",), lambda n: 32 * n * n, max_qubits=1000),
)}

# ------------------------------------------------------------------ the common entry
_trace: contextvars.ContextVar[list | None] = contextvars.ContextVar("sansqrit_trace", default=None)
_budget: contextvars.ContextVar[int | None] = contextvars.ContextVar("sansqrit_budget", default=None)


def enter(name: str, n_qubits: int, *, bytes_needed: int | None = None) -> None:
    """Called by every engine before it allocates. Raises a typed error, or notes the start and returns."""
    e = ENGINES.get(name)
    if e is None:
        raise FeatureNotAvailableError(f"the engine {name!r} is not declared")
    if e.max_qubits is not None and n_qubits > e.max_qubits:
        raise ResourceLimitExceeded(f"{name} is limited to {e.max_qubits} qubits")
    limit = _budget.get()
    if limit is not None:
        need = e.first_bytes(n_qubits) if bytes_needed is None else bytes_needed
        if need > limit:
            raise ResourceLimitExceeded(f"{name} needs {need:,} bytes for {n_qubits} qubits, {limit:,} are allowed", details={"engine": name, "bytes": need, "limit": limit})
    if e.needs and find_spec(e.needs) is None:
        raise FeatureNotAvailableError(f"{name} needs the package {e.needs}")
    seen = _trace.get()
    if seen is not None:
        seen.append((name, n_qubits))


@contextmanager
def trace() -> Iterator[list[tuple[str, int]]]:
    """The list fills with (engine, qubits) for every calculation that starts inside the ``with`` block."""
    token = _trace.set([])
    try:
        yield _trace.get()  # type: ignore[misc]
    finally:
        _trace.reset(token)


@contextmanager
def memory_budget(max_bytes: int) -> Iterator[None]:
    """Every engine started inside the block, also one inside a library function, must fit into ``max_bytes`` at its start."""
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValidationError("give a positive number of bytes")
    outer = _budget.get()
    token = _budget.set(max_bytes if outer is None else min(outer, max_bytes))
    try:
        yield
    finally:
        _budget.reset(token)


# ------------------------------------------------------------------ plan
@dataclass(frozen=True)
class ExecutionPlan:
    task: str
    engine: str
    reason: str
    exact: bool
    approximation: str
    bytes: int
    max_bytes: int
    steps: float
    refused: Mapping[str, str]
    others: tuple[str, ...]
    circuit_digest: str

    def explain(self) -> str:
        lines = [f"{self.task}: {self.engine} ({ENGINES[self.engine].form})", f"  {self.reason}", f"  up to {self.bytes:,} bytes of {self.max_bytes:,} allowed, about {self.steps:.3g} steps",
                 f"  {'exact' if self.exact else 'approximate: ' + self.approximation}"]
        lines += [f"  possible too: {', '.join(self.others)}"] if self.others else []
        return "\n".join(lines + [f"  not {k}: {v}" for k, v in self.refused.items()])

    def to_dict(self) -> dict[str, Any]:
        return {**{k: getattr(self, k) for k in ("task", "engine", "reason", "exact", "approximation", "bytes", "max_bytes", "steps", "circuit_digest")}, "refused": dict(self.refused), "others": list(self.others), "schema": "sansqrit.execution-plan/1"}


@dataclass(frozen=True)
class Answer:
    value: Any
    plan: ExecutionPlan
    seconds: float
    error_bound: float = 0.0
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _Question:
    circuit: Any
    task: str
    shots: int
    seed: int | None
    observable: Any
    basis: tuple[int, ...]
    max_bytes: int
    approximate: bool
    tolerance: float
    facts: Mapping[str, Any]


def _facts(c: Any) -> dict[str, Any]:
    from .capability_a21 import _CLIFFORD
    from .learned_a28 import describe
    dynamic = c.has_mid_circuit_measurement() or any(i.name == "reset" or i.condition is not None for i in c)
    gates = [i for i in c if i.is_gate]
    parent = list(range(c.n_qubits))

    def root(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q
    crossing = [0] * max(1, c.n_qubits - 1)  # doublings of the bond at each cut, at most
    for i in gates:
        for q in i.qubits[1:]:
            parent[root(q)] = root(i.qubits[0])
        for k in range(min(i.qubits, default=0), max(i.qubits, default=0)):
            left = sum(q <= k for q in i.qubits)
            crossing[k] += 2 * min(left, len(i.qubits) - left)
    sizes: dict[int, int] = {}
    for q in range(c.n_qubits):
        sizes[root(q)] = sizes.get(root(q), 0) + 1
    bond = max((min(x, k + 1, c.n_qubits - k - 1) for k, x in enumerate(crossing)), default=0)
    out = {"dynamic": dynamic, "gates": len(gates), "widest": max((len(i.qubits) for i in gates), default=0), "largest_part": max(sizes.values()), "log2_bond": bond,
           "outside": next((i.name for i in gates if i.name not in _CLIFFORD and i.name not in {"barrier"}), ""), "measured": any(i.name == "measure" for i in c)}
    if not dynamic:
        plain = type(c)(c.n_qubits, 0, [i for i in c if i.is_gate])
        out |= {k: v for k, v in describe(plain).items() if k in {"log2_support", "log2_work"}}
    return out


def _paulis(q: _Question) -> list[tuple[complex, dict[int, str]]]:
    from .quantum.observables import PauliSum
    o, n = q.observable, q.circuit.n_qubits
    if isinstance(o, PauliSum):
        if o.n_qubits != n:
            raise ValidationError("the observable is for another number of qubits")
        return [(complex(v), {n - 1 - k: p for k, p in enumerate(word) if p != "I"}) for word, v in o.terms.items()]
    if isinstance(o, Mapping) and all(type(k) is int and 0 <= k < n and v in {"I", "X", "Y", "Z"} for k, v in o.items()):
        return [(1 + 0j, {k: v for k, v in o.items() if v != "I"})]
    raise ValidationError('the observable is a PauliSum or a mapping such as {0: "Z", 3: "X"}')


def _rough(q: _Question) -> bool:
    """Whether the matrix product state may be cut. Small bonds are kept complete even if cutting is allowed."""
    return q.approximate and q.facts["log2_bond"] > 8


def _cone_width(q: _Question) -> int:
    from .tensor_a8 import lightcone
    return max((lightcone(q.circuit, p)[0].n_qubits for _, p in _paulis(q) if p), default=1)


def _look(name: str, q: _Question) -> tuple[str, int, float, str]:
    """(reason against it or "", bytes in the worst case, steps in units of one amplitude, reason for it)."""
    f, n, g = q.facts, q.circuit.n_qubits, max(1, q.facts["gates"])
    e = ENGINES[name]
    if q.task not in e.tasks:
        return f"does not calculate {q.task}", 0, 0, ""
    if f["dynamic"] and not e.dynamic:
        return "the circuit measures, resets or decides while it runs", 0, 0, ""
    if name == "dense":
        need = 64 << n
        return "", need, (g << n) * (q.shots if f["dynamic"] else 1) + 2000 * g, "every amplitude is stored"
    if name == "basis":
        support = int(f["log2_support"])
        if f["widest"] > 10:
            return f"a gate acts on {f['widest']} qubits, 10 are allowed", 0, 0, ""
        return "", 400 << support, 60.0 * 2 ** min(f["log2_work"], 1000) + 5000 * g, f"at most 2^{support} amplitudes can differ from zero"
    if name == "stabilizer":
        if f["outside"]:
            return f"{f['outside']} is not a Clifford gate", 0, 0, ""
        shots = q.shots if q.task == "counts" else 1
        return "", 400 * n + n * n + shots * (n // 8 + 1) * 2, 200.0 * g * (1 + n / 64) + n * n + shots * n / 8, "all gates are Clifford gates"
    if name == "factor":
        k = f["largest_part"]
        if k > 14:
            return f"{k} qubits are connected, 14 are allowed", 0, 0, ""
        if f["widest"] > 5:
            return f"a gate acts on {f['widest']} qubits, 5 are allowed", 0, 0, ""
        return "", 64 * n + n * (64 << k), 20.0 * (g << k) + 3000 * g + 4.0 * q.shots * n, f"at most {k} qubits are connected"
    if name == "diagram":
        if f["widest"] > 5:
            return f"a gate acts on {f['widest']} qubits, 5 are allowed", 0, 0, ""
        if n > 100:
            return "diagrams are limited to 100 qubits", 0, 0, ""
        nodes = min(1 << min(n, 40), 250_000)
        return "", 512 * nodes, 3000.0 * g * min(1 << min(n, 40), 2_000) + 200.0 * q.shots * n, "equal parts of the state are stored once; it stops when there are too many different ones"
    if name == "cone":
        k = _cone_width(q)
        return "", 64 << k, (g << k) + 5000.0 * g * len(_paulis(q)), f"only {k} qubits reach the observable"
    if name == "tensors":
        if f["widest"] > 5:
            return f"a gate acts on {f['widest']} qubits, 5 are allowed", 0, 0, ""
        width = min(20, max(f["log2_bond"], 2))
        return "", 16 << 20, 20_000.0 * (g + n) * len(q.basis) + 4.0 * (g << width), "the network is contracted once for each amplitude; it stops above 2^20 numbers in one tensor"
    # train
    bond = int(f["log2_bond"])
    if f["widest"] > 5:
        return f"a gate acts on {f['widest']} qubits, 5 are allowed", 0, 0, ""
    if not q.approximate and bond > 10:
        return f"an exact result may need 2^{bond} numbers per bond; allow_approximate=True permits a limit", 0, 0, ""
    size = 1 << min(bond, 8 if q.approximate else 10)
    return "", 64 * n * size * size, 30_000.0 * g + 40.0 * g * size ** 3 + (4.0 * n * q.shots * (size * size + 10) if q.task == "counts" else 0), f"bonds between neighbours of at most 2^{bond}"


def _question(circuit, task, *, shots=1024, seed=None, observable=None, basis=0, max_bytes=1 << 30, allow_approximate=False, tolerance=1e-8) -> _Question:
    from .interop import as_ir
    c = as_ir(circuit)
    if task not in TASKS:
        raise ValidationError(f"task must be one of {', '.join(TASKS)}")
    if not c.is_bound():
        raise ValidationError("give every parameter a value first")
    if type(shots) is not int or shots < 1 or type(max_bytes) is not int or max_bytes < 1 or not 0 <= tolerance < 1:
        raise ValidationError("shots and max_bytes must be positive, and the tolerance between 0 and 1")
    many = (basis,) if type(basis) is int else tuple(basis)
    if task == "amplitude" and (not many or any(type(b) is not int or not 0 <= b < 1 << c.n_qubits for b in many)):
        raise ValidationError("basis is a number of a basis state, or several")
    if (task == "expectation") != (observable is not None):
        raise ValidationError('an observable belongs to the task "expectation", and only to it')
    if task != "counts" and any(i.name == "measure" for i in c):
        raise ValidationError(f"{task} needs a circuit without measurements")
    q = _Question(c, task, shots, seed, observable, many, max_bytes, bool(allow_approximate), float(tolerance), _facts(c))
    if task == "expectation":
        _paulis(q)
    return q


def _plan(q: _Question, engine: str, refused: Mapping[str, str] = {}) -> ExecutionPlan:
    names = [k for k, e in ENGINES.items() if e.tasks]
    if engine != "auto" and engine not in names:
        raise FeatureNotAvailableError(f"the planner has the engines {', '.join(names)}")
    no, yes = dict(refused), []
    for name in names if engine == "auto" else [engine]:
        if name in no:
            continue
        why, need, steps, reason = _look(name, q)
        approximate = name == "train" and _rough(q)
        limit = min(q.max_bytes, _budget.get() or q.max_bytes)
        if not why and need > limit:
            why = f"needs up to {need:,} bytes, {limit:,} are allowed" if need < 1 << 80 else f"needs up to 2^{need.bit_length() - 1} bytes, {limit:,} are allowed"
        if why:
            no[name] = why
        else:
            yes.append((approximate, steps, name, need, reason))
    if not yes:
        kind = ResourceLimitExceeded if any("bytes" in v or "allowed" in v or "limited" in v for v in no.values()) else FeatureNotAvailableError
        raise kind(f"no engine can calculate {q.task} here: " + "; ".join(f"{k}: {v}" for k, v in no.items() if v != f"does not calculate {q.task}" or len(no) == 1), details={"refused": no})
    yes.sort(key=lambda x: x[:2])
    approximate, steps, name, need, reason = yes[0]
    from .compiler_a10 import digest
    return ExecutionPlan(q.task, name, reason, not approximate, "at most 256 numbers per bond; the answer carries a bound on the error" if approximate else "", need, min(q.max_bytes, _budget.get() or q.max_bytes), steps, no, tuple(x[2] for x in yes[1:]), digest(q.circuit))


def plan_execution(circuit: Any, task: str = "counts", *, engine: str = "auto", **options: Any) -> ExecutionPlan:
    """Choose without calculating. Options: shots, seed, observable, basis, max_bytes, allow_approximate, tolerance."""
    return _plan(_question(circuit, task, **options), engine)


# ------------------------------------------------------------------ run
def _project(counts: Mapping[str, int], c: Any) -> dict[str, int]:
    measures = [i for i in c if i.name == "measure"]
    if not measures:
        return dict(counts)
    out: dict[str, int] = {}
    for key, k in counts.items():
        bits = ["0"] * c.n_clbits
        for m in measures:
            for a, b in zip(m.qubits, m.clbits):
                bits[b] = key[-1 - a]
        word = "".join(reversed(bits))
        out[word] = out.get(word, 0) + k
    return out


def _draw(amplitudes: Any, n: int, shots: int, seed: int | None) -> dict[str, int]:
    import numpy as np
    index = np.array(list(amplitudes), object) if isinstance(amplitudes, Mapping) else range(len(amplitudes))
    p = np.abs(np.array(list(amplitudes.values())) if isinstance(amplitudes, Mapping) else amplitudes) ** 2
    if not abs(p.sum() - 1) < 1e-7:
        raise ValidationError("the state is not normalized")
    drawn = np.random.default_rng(seed).multinomial(shots, p / p.sum())
    return {format(int(index[k]), f"0{n}b"): int(drawn[k]) for k in np.flatnonzero(drawn)}


def _mean(amplitudes: Mapping[int, complex], pauli: Mapping[int, str]) -> complex:
    x = sum(1 << k for k, p in pauli.items() if p in "XY")
    z = sum(1 << k for k, p in pauli.items() if p in "YZ")
    phase = 1j ** sum(p == "Y" for p in pauli.values())
    return phase * sum(complex(amplitudes.get(b ^ x, 0)).conjugate() * a * (-1) ** ((b & z).bit_count() & 1) for b, a in amplitudes.items())


def _run(name: str, q: _Question) -> tuple[Any, float, dict[str, Any]]:
    import numpy as np
    c, n = q.circuit, q.circuit.n_qubits
    plain = type(c)(n, 0, [i for i in c if i.is_gate], c.name, global_phase=c.global_phase) if not q.facts["dynamic"] else c
    if name == "dense":
        from .quantum.simulator import StatevectorSimulator, apply_matrix
        from .quantum.matrices import gate_matrix
        top = max(1, (q.max_bytes // 64).bit_length() - 1)
        if q.facts["dynamic"]:
            return StatevectorSimulator(max_qubits=top, seed=q.seed).run(c, q.shots), 0.0, {}
        psi = StatevectorSimulator(max_qubits=top).statevector(plain)
        if q.task == "state":
            return psi, 0.0, {}
        if q.task == "amplitude":
            return {b: complex(psi[b]) for b in q.basis}, 0.0, {}
        if q.task == "counts":
            return _project(_draw(psi, n, q.shots, q.seed), c), 0.0, {}
        total = 0j
        for v, pauli in _paulis(q):
            phi = psi
            for k, p in pauli.items():
                phi = apply_matrix(phi, n, gate_matrix(p, (), 1), (k,))
            total += v * np.vdot(psi, phi)
        return total, 0.0, {}
    if name == "basis":
        from .lower_a27 import lower
        s, _ = lower(plain).run(max_support=max(1, q.max_bytes // 400))
        details = {"amplitudes": len(s)}
        if q.task == "state":
            return s, 0.0, details
        if q.task == "amplitude":
            return {b: complex(s.get(b, 0)) for b in q.basis}, 0.0, details
        if q.task == "counts":
            return _project(_draw(s, n, q.shots, q.seed), c), 0.0, details
        return sum(v * _mean(s, p) for v, p in _paulis(q)), 0.0, details
    if name == "stabilizer":
        from .sampler_a29 import StabilizerState
        t = StabilizerState.from_circuit(plain)
        return (_project(t.sample(q.shots, seed=q.seed).counts(), c) if q.task == "counts" else sum(v * t.expectation(p) for v, p in _paulis(q))), 0.0, {}
    if name in {"factor", "diagram"}:
        from .emulator import Emulator
        r = Emulator(max_dense_bytes=q.max_bytes, max_shots=max(q.shots, 1)).run(c, shots=q.shots, seed=q.seed, backend="factor" if name == "factor" else "dd")
        return r.counts, 0.0, {k: v for k, v in r.metadata.items() if k in {"blocks", "peak_block_qubits", "reachable_nodes"}}
    if name == "cone":
        from .tensor_a8 import local_expectation
        top = max(1, (q.max_bytes // 64).bit_length() - 1)
        return sum(v * local_expectation(plain, p, max_qubits=top) for v, p in _paulis(q)), 0.0, {}
    if name == "tensors":
        from .tensor_a8 import selected_amplitude
        return {b: selected_amplitude(plain, b).amplitude for b in q.basis}, 0.0, {}
    from .structures_a29 import Train
    rough = _rough(q)
    t = Train.from_circuit(plain, max_bond=256 if rough else 1024, tolerance=q.tolerance if rough else 1e-14, exact=not rough)
    details = {"peak_bond": t.history["peak_bond"]}
    if q.task == "amplitude":
        return {b: complex(t.entry(b)) for b in q.basis}, t.error, details
    if q.task == "counts":  # the bound is for the probability of any set of results
        return _project(t.sample(q.shots, seed=q.seed), c), min(1.0, 2 * t.error), details
    norm = t.overlap(t).real
    total = 0j
    weight = 0.0
    for v, p in _paulis(q):
        total += v * Train.from_terms(n, [(1.0, p)]).expectation(t) / norm
        weight += abs(v)
    return total, 4 * weight * t.error, details  # the normalized state is at most twice as far away as the cut one


def execute(circuit: Any, task: str = "counts", *, engine: str = "auto", **options: Any) -> Answer:
    """Plan and calculate. An engine that reaches its limit while running is noted in ``plan.refused``, and the next one is tried."""
    q, refused = _question(circuit, task, **options), {}
    while True:
        plan = _plan(q, engine, refused)
        start = time.perf_counter()
        try:
            value, bound, details = _run(plan.engine, q)
        except (ResourceLimitExceeded, FeatureNotAvailableError) as exc:
            if engine != "auto":
                raise
            refused = {**plan.refused, plan.engine: f"stopped while running, a limit allowed no more: {exc}"}
            continue
        if task == "expectation":
            value = complex(value)
            value = value.real if math.isclose(value.imag, 0, abs_tol=1e-9 * (1 + abs(value))) else value
        elif task == "amplitude" and type(options.get("basis", 0)) is int:
            value = value[q.basis[0]]
        return Answer(value, plan, time.perf_counter() - start, bound, details)


def engine_table() -> list[dict[str, Any]]:
    return [{"engine": e.name, "form": e.form, "tasks": list(e.tasks), "exact": e.exact, "measurements_inside": e.dynamic, "needs": e.needs, "available": not e.needs or find_spec(e.needs) is not None, "entries": ["sansqrit." + x for x in e.entries]} for e in ENGINES.values()]


__all__ = ["TASKS", "Engine", "ENGINES", "enter", "trace", "memory_budget", "ExecutionPlan", "Answer", "plan_execution", "execute", "engine_table"]
