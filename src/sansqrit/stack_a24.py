"""Compiler stack with source maps: circuit, dependency graph, mapped circuit, schedule and target artifact.

    artifact = compile_stack(circuit, device)
    artifact.origins(5)              # which source instructions output instruction 5 comes from
    artifact.export("qasm3")         # text plus a report of what the format could not carry

Each pass names the properties it needs, those it establishes and those it destroys. The manager refuses a pass whose needs are
not met, checks every established property on the actual circuit, and records the seed of passes that use random numbers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, Callable, Iterable

import numpy as np

from .compiler import CompilerTarget, _copy_validated, compile_circuit
from .compiler_passes import dependency_graph, lower_three, single_qubit_euler, validate_target
from .device_profile import DeviceProfile
from .errors import ResourceLimitExceeded, SansqritError, ValidationError
from .quantum.circuit_ir import CircuitIR, Instruction

MAX_OPERATIONS = 100_000


@dataclass(frozen=True)
class Unit:
    """One instruction and the indices of the source instructions it comes from. Empty means the compiler added it."""

    ins: Instruction
    origins: frozenset[int]


@dataclass
class Work:
    """The program between two passes."""

    units: list[Unit]
    n_qubits: int
    n_clbits: int
    global_phase: float
    device: DeviceProfile | None
    properties: set[str] = field(default_factory=set)
    facts: dict[str, Any] = field(default_factory=dict)
    removed: dict[int, str] = field(default_factory=dict)

    def circuit(self) -> CircuitIR:
        c = CircuitIR(self.n_qubits, self.n_clbits, global_phase=self.global_phase)
        for u in self.units:
            _add(c, u.ins)
        return c


def _add(c: CircuitIR, i: Instruction, qubits=None) -> None:
    c.append(i.name, i.qubits if qubits is None else qubits, i.params, clbits=i.clbits, condition=i.condition, matrix=i.matrix, label=i.label)


# ------------------------------------------------------------------ properties, each with a check on the real circuit
def _connected(w: Work) -> bool:
    if w.device is None:
        return True
    edges = {frozenset(e) for e in w.device.coupling}
    return all(len(u.ins.qubits) < 2 or not u.ins.is_gate or len(u.ins.qubits) == 2 and frozenset(u.ins.qubits) in edges for u in w.units)


def _on_device(w: Work) -> bool:
    if w.device is None:
        return True
    return validate_target(w.circuit(), CompilerTarget(tuple(w.device.coupling), frozenset(w.device.basis), w.device.name, w.device.directed))


def _scheduled(w: Work) -> bool:
    rows = w.facts.get("schedule")
    if rows is None or len(rows) != len(w.units):
        return False
    parents = dependency_graph(w.circuit())
    return all(rows[k][0] >= rows[p][0] + rows[p][1] - 1e-15 for k, ps in enumerate(parents) for p in ps)


PROPERTIES: dict[str, Callable[[Work], bool]] = {
    "two_qubit_gates": lambda w: all(not u.ins.is_gate or len(u.ins.qubits) <= 2 for u in w.units),
    "connected": _connected,
    "native": _on_device,
    "scheduled": _scheduled,
}


def _problem(name: str, work: Work) -> str:
    """Empty if the property holds, otherwise the end of an error message."""
    try:
        return "" if PROPERTIES[name](work) else "."
    except ValidationError as exc:
        return f": {exc}"


@dataclass(frozen=True)
class StackPass:
    name: str
    stage: str
    run: Callable[[Work, int], None]
    needs: tuple[str, ...] = ()
    gives: tuple[str, ...] = ()
    breaks: tuple[str, ...] = ()
    uses_seed: bool = False


class StackManager:
    """Runs passes in order and keeps a record of each."""

    def __init__(self, passes: Iterable[StackPass], *, seed: int = 0, max_operations: int = MAX_OPERATIONS):
        self.passes, self.seed, self.max_operations = tuple(passes), seed, max_operations
        unknown = {p for s in self.passes for p in (*s.needs, *s.gives, *s.breaks)} - set(PROPERTIES)
        if unknown or type(seed) is not int or seed < 0:
            raise ValidationError(f"unknown properties {sorted(unknown)}" if unknown else "seed must be a non-negative integer")

    def run(self, work: Work) -> list[dict[str, Any]]:
        trace, source = [], frozenset().union(*(u.origins for u in work.units)) if work.units else frozenset()
        for p in self.passes:
            missing = [n for n in p.needs if n not in work.properties]
            if missing:
                raise ValidationError(f"pass {p.name} needs {', '.join(missing)}, which no earlier pass established")
            before = len(work.units)
            p.run(work, self.seed)
            if len(work.units) > self.max_operations:
                raise ResourceLimitExceeded(f"pass {p.name} produced more than {self.max_operations} operations")
            work.properties -= set(p.breaks)
            for name in p.gives:
                if problem := _problem(name, work):
                    raise ValidationError(f"pass {p.name} did not establish {name}{problem}")
                work.properties.add(name)
            for name in sorted(work.properties - set(p.gives)):  # a pass that breaks a property has to say so
                if problem := _problem(name, work):
                    raise ValidationError(f"pass {p.name} broke {name} without declaring it{problem}")
            lost = source - frozenset().union(frozenset(), *(u.origins for u in work.units)) - set(work.removed)
            if lost:
                raise ValidationError(f"pass {p.name} lost track of source instructions {sorted(lost)[:5]}")
            trace.append({"pass": p.name, "stage": p.stage, "needs": list(p.needs), "gives": list(p.gives), "breaks": list(p.breaks), "seed": self.seed if p.uses_seed else None,
                          "before": before, "after": len(work.units), "properties": sorted(work.properties), "digest": _digest(work.circuit())})
        return trace


def _digest(c: CircuitIR) -> str:
    return sha256(c.to_json(sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------ passes
def _each(work: Work, lower: Callable[[CircuitIR], CircuitIR], when: Callable[[Instruction], bool]) -> None:
    """Rewrite instructions one at a time on their own wires, so that the origin of every result is known."""
    out: list[Unit] = []
    for u in work.units:
        if not when(u.ins):
            out.append(u)
            continue
        local = CircuitIR(len(u.ins.qubits), work.n_clbits)
        _add(local, u.ins, range(len(u.ins.qubits)))
        small = lower(local)
        work.global_phase += small.global_phase
        for i in small:
            q = tuple(u.ins.qubits[k] for k in i.qubits)
            out.append(Unit(Instruction(i.name, q, i.params, i.clbits, i.condition, i.matrix, i.label), u.origins))
        if not len(small):
            for k in u.origins:
                work.removed[k] = "is the identity"
    work.units = out


def _to_two_qubit(work: Work, seed: int) -> None:
    from .synthesis_a22 import synthesize_unitary

    def lower(c: CircuitIR) -> CircuitIR:
        i = c.instructions[0]
        if i.condition is None and i.name in {"MCX", "MCZ"} and len(i.qubits) > 3 or i.name == "unitary" and len(i.qubits) > 2:
            if i.condition is not None:
                raise ValidationError("a conditional gate on more than three qubits cannot be lowered")
            return synthesize_unitary(c.unitary_matrix())[0]
        return lower_three(c)
    _each(work, lower, lambda i: i.is_gate and len(i.qubits) > 2)


_CANCEL = {"X": "X", "Y": "Y", "Z": "Z", "H": "H", "S": "Sdg", "Sdg": "S", "T": "Tdg", "Tdg": "T", "SX": "SXdg", "SXdg": "SX", "CNOT": "CNOT", "CZ": "CZ", "SWAP": "SWAP", "ECR": "ECR"}


def _cancel(work: Work, seed: int) -> None:
    """Remove a gate and its inverse when nothing in between touches their wires."""
    out: list[Unit | None] = []
    last: dict[int, list[int]] = {q: [] for q in range(work.n_qubits)}  # positions in ``out`` on each wire
    for u in work.units:
        i = u.ins
        plain = i.is_gate and i.condition is None and not i.params and i.matrix is None and i.label is None
        tops = {last[q][-1] if last[q] else None for q in i.qubits}
        k = tops.pop() if len(tops) == 1 else None
        p = out[k] if k is not None else None
        same = p is not None and (p.ins.qubits == i.qubits or i.name in {"CZ", "SWAP"} and set(p.ins.qubits) == set(i.qubits))
        if plain and same and p.ins.condition is None and p.ins.label is None and _CANCEL.get(i.name) == p.ins.name:
            out[k] = None
            for q in i.qubits:
                last[q].pop()
            for o in u.origins | p.origins:
                work.removed[o] = "cancelled with its inverse"
            continue
        for q in i.qubits:
            last[q].append(len(out))
        out.append(u)
    work.units = [u for u in out if u is not None]
    for u in work.units:  # an instruction that was only partly cancelled is still present
        for o in u.origins:
            work.removed.pop(o, None)


def _fuse(work: Work, seed: int) -> None:
    """Join runs of bound one-qubit gates into one U3. The result comes from all of them."""
    from .quantum.simulator import instruction_matrix
    out: list[Unit] = []
    pending: dict[int, list[Unit]] = {}

    def flush(q: int) -> None:
        run = pending.pop(q, [])
        if len(run) == 1:
            out.append(run[0])
        elif run:
            m = np.eye(2, dtype=complex)
            for u in run:
                m = instruction_matrix(u.ins) @ m
            origins = frozenset().union(*(u.origins for u in run))
            phase, theta, phi, lam = single_qubit_euler(m)
            work.global_phase += phase
            if np.allclose(m, m[0, 0] * np.eye(2), atol=1e-12):
                for o in origins:
                    work.removed[o] = "joined gates are the identity"
                return
            out.append(Unit(Instruction("U3", (q,), (theta, phi, lam)), origins))
    for u in work.units:
        i = u.ins
        if i.is_gate and len(i.qubits) == 1 and i.condition is None and not i.parameters and i.label is None:
            pending.setdefault(i.qubits[0], []).append(u)
            continue
        for q in (range(work.n_qubits) if i.name == "barrier" and not i.qubits else i.qubits):
            flush(q)
        out.append(u)
    for q in list(pending):
        flush(q)
    work.units = out
    for u in work.units:
        for o in u.origins:
            work.removed.pop(o, None)


def _route(work: Work, seed: int) -> None:
    """Place and route with SABRE, then match every output operation with the source operation it carries out."""
    from .routing_a22 import sabre_route
    device = work.device
    if device is None:
        work.facts.update(initial_layout=list(range(work.n_qubits)), final_layout=list(range(work.n_qubits)), swaps=0)
        return
    before = work.circuit()
    routed = sabre_route(before, device.coupling, width=device.qubits, seed=seed)
    where = {p: q for q, p in enumerate(routed.initial_layout)}  # physical wire -> program wire
    waiting: dict[Any, list[int]] = {}
    for k, u in enumerate(work.units):
        for key in _keys(u.ins):
            waiting.setdefault(key, []).append(k)
    out = []
    for i in routed.circuit:
        q = tuple(where.get(p) for p in i.qubits)
        nxt = {(waiting.get(("q", x)) or [None])[0] for x in q}
        k = nxt.pop() if len(nxt) == 1 else None
        src = work.units[k].ins if k is not None else None
        if src is not None and (src.name, src.qubits, src.params, src.clbits, src.condition) == (i.name, q, i.params, i.clbits, i.condition):
            for key in _keys(src):
                if waiting[key].pop(0) != k:
                    raise ValidationError("routing changed the order of dependent operations")
            out.append(Unit(i, work.units[k].origins))
        elif i.name == "SWAP" and i.condition is None:
            a, b = i.qubits
            where[a], where[b] = where.get(b), where.get(a)
            out.append(Unit(i, frozenset()))
        else:
            raise ValidationError(f"routing produced {i.name}, which has no source operation")
    if any(waiting.values()):
        raise ValidationError("routing dropped operations")
    final = {q: p for p, q in where.items() if q is not None}
    work.units, work.n_qubits, work.global_phase = out, routed.circuit.n_qubits, routed.circuit.global_phase
    work.facts.update(initial_layout=list(routed.initial_layout), final_layout=[final[q] for q in range(before.n_qubits)], swaps=sum(not u.origins for u in out))


def _keys(i: Instruction) -> list[tuple[str, int]]:
    return [("q", q) for q in i.qubits] + [("c", b) for b in i.clbits] + ([("c", i.condition[0])] if i.condition else [])


def _to_native(work: Work, seed: int) -> None:
    device = work.device
    if device is None:
        return
    from .synthesis_a22 import native_set, translate_basis
    edges = set(device.coupling) if device.directed else {p for a, b in device.coupling for p in ((a, b), (b, a))}
    rule = native_set(device.basis)
    cache: dict[Any, CircuitIR] = {}

    def lower_on(qubits):
        def lower(c: CircuitIR) -> CircuitIR:
            pairs = tuple(p for p in ((0, 1), (1, 0)) if (qubits[p[0]], qubits[p[1]]) in edges) if len(qubits) == 2 else ()
            key = (pairs, c.to_json())
            if key not in cache:
                if rule is not None and c.is_bound():
                    cache[key] = translate_basis(c, rule, directed_edges=pairs)[0]
                    return cache[key]
                cache[key] = compile_circuit(c, target=CompilerTarget(pairs, frozenset(device.basis), device.name, device.directed), optimize=False).circuit
            return cache[key]
        return lower
    done: list[Unit] = []
    units = work.units
    for u in units:
        legal = not u.ins.is_gate or u.ins.name in device.basis and (len(u.ins.qubits) < 2 or u.ins.qubits in edges)
        work.units = [u]
        if not legal:
            _each(work, lower_on(u.ins.qubits), lambda i: True)
        done += work.units
    work.units = done
    for u in done:
        for o in u.origins:
            work.removed.pop(o, None)


def _schedule(work: Work, seed: int) -> None:
    if work.device is None:
        raise ValidationError("a schedule needs a device with durations")
    from .compiler_passes import schedule
    plan = schedule(work.circuit(), {"measure": 1e-6, "reset": 1e-6, **work.device.durations_seconds})
    work.facts["schedule"] = [(r["start"], r["duration"]) for r in plan["instructions"]]
    work.facts["duration_seconds"] = plan["makespan"]


ALL = ("two_qubit_gates", "connected", "native", "scheduled")
PASSES = {p.name: p for p in (
    StackPass("two_qubit", "dag", _to_two_qubit, gives=("two_qubit_gates",), breaks=("connected", "native", "scheduled")),
    StackPass("cancel", "dag", _cancel, breaks=("scheduled",)),
    StackPass("fuse", "dag", _fuse, breaks=("native", "scheduled")),
    StackPass("route", "mapped", _route, needs=("two_qubit_gates",), gives=("connected",), breaks=("native", "scheduled"), uses_seed=True),
    StackPass("native", "mapped", _to_native, needs=("two_qubit_gates", "connected"), gives=("native",), breaks=("scheduled",)),
    StackPass("schedule", "scheduled", _schedule, needs=("native",), gives=("scheduled",)),
)}
DEFAULT = ("two_qubit", "cancel", "fuse", "cancel", "route", "native", "cancel", "schedule")


@dataclass(frozen=True)
class TargetArtifact:
    """The result: program, layout, schedule, trace and the origin of every instruction."""

    source: CircuitIR
    circuit: CircuitIR
    source_map: tuple[tuple[int, ...], ...]
    removed: dict[int, str]
    initial_layout: tuple[int, ...]
    final_layout: tuple[int, ...]
    schedule: tuple[tuple[float, float], ...] | None
    duration_seconds: float | None
    device: str | None
    trace: tuple[dict[str, Any], ...]

    def origins(self, index: int) -> tuple[int, ...]:
        """Source instructions of output instruction ``index``; empty for operations added by routing."""
        if type(index) is not int or not 0 <= index < len(self.source_map):
            raise ValidationError(f"instruction index must be from 0 to {len(self.source_map) - 1}")
        return self.source_map[index]

    def outputs(self, index: int) -> tuple[int, ...]:
        """Output instructions that source instruction ``index`` became."""
        if type(index) is not int or not 0 <= index < len(self.source):
            raise ValidationError(f"source index must be from 0 to {len(self.source) - 1}")
        return tuple(k for k, o in enumerate(self.source_map) if index in o)

    def verify(self) -> bool:
        """Exact comparison with the source on every basis state, for bound programs of gates on at most 8 device qubits."""
        n, m = self.source.n_qubits, self.circuit.n_qubits
        if m > 8 or not self.source.is_bound() or any(not i.is_gate and i.name != "barrier" or i.condition for i in self.source):
            raise ResourceLimitExceeded("verification covers bound programs of unconditional gates on at most 8 device qubits")
        u, v = self.source.unitary_matrix(), self.circuit.unitary_matrix()
        x = np.arange(1 << n)
        put = lambda layout: sum(((x >> q) & 1) << p for q, p in enumerate(layout))
        want = np.zeros((1 << m, 1 << n), dtype=complex)
        want[put(self.final_layout)] = u
        return bool(np.allclose(v[:, put(self.initial_layout)], want, atol=1e-7))

    def manifest(self) -> dict[str, Any]:
        return {"schema": "sansqrit.artifact/1", "source_sha256": _digest(self.source), "circuit_sha256": _digest(self.circuit), "device": self.device, "source_map": [list(o) for o in self.source_map],
                "removed": {str(k): v for k, v in self.removed.items()}, "initial_layout": list(self.initial_layout), "final_layout": list(self.final_layout),
                "schedule": [list(r) for r in self.schedule] if self.schedule is not None else None, "duration_seconds": self.duration_seconds, "trace": [dict(t) for t in self.trace]}

    def export(self, format: str = "sqir") -> dict[str, Any]:
        """The program in another format with a report of what that format cannot carry. Constructs that would change the meaning are refused."""
        report = export_report(self.circuit, format)
        lost = list(report["losses"]) + ["layout, source map and trace are not part of the program; keep manifest() with it"]
        if self.schedule is not None:
            lost.append("start times are not part of the program; keep manifest() with it")
        return {**report, "losses": lost, "manifest": self.manifest()}


def _constructs(c: CircuitIR) -> list[str]:
    from .formats_a23 import CONSTRUCTS
    simple = {"I", "X", "Y", "Z", "H", "S", "Sdg", "CNOT", "CZ", "CY", "SWAP"}
    used = set()
    for i in c:
        if i.is_gate:
            used.add("custom unitary" if i.name == "unitary" else "ECR, iSWAP and MS" if i.name in {"ECR", "iSWAP", "MS"} else
                     "four or more controls" if i.name in {"MCX", "MCZ"} and len(i.qubits) > 4 else "Clifford gates" if i.name in simple else "rotations and Toffoli")
        elif i.name in {"reset", "barrier"}:
            used.add(i.name)
        if i.condition is not None:
            used.add("condition on one bit")
    if any(i.name == "measure" for i in c):
        used.add("measurement in the middle" if c.has_mid_circuit_measurement() else "measurement at the end")
    if c.num_parameters:
        used.add("free parameters")
    if c.global_phase:
        used.add("global phase")
    return [k for k in CONSTRUCTS if k in used]


def export_report(c: CircuitIR, format: str) -> dict[str, Any]:
    """Export with the constructs in use, how the format handles each, and every loss."""
    from .compiler import export_circuit
    from .formats_a23 import format_support, same_circuit
    support = format_support(format)
    used = {k: support["constructs"][k] for k in _constructs(c)}
    losses, plain = [], _copy_validated(c)
    if format in {"qasm2", "qasm3", "qiskit-py", "cirq-py"} and c.global_phase:
        plain.global_phase = 0.0
        used["global phase"] = "left out"
        losses.append(f"global phase of {c.global_phase:.12g} rad; it has no effect on measured results of the whole program")
    if format == "stim" and c.global_phase:
        losses.append("global phase is not tracked by Stim")
    if format == "cirq-py" and "barrier" in used:
        losses.append("barriers")
    if format not in {"sqir"} and any(i.label for i in c):
        losses.append("instruction labels")
    if format not in {"sqir"} and c.metadata:
        losses.append("circuit metadata")
    try:
        if format == "stim":
            from .sdk_a21 import to_stim
            payload = to_stim(plain)
        else:
            payload = export_circuit(plain, format)
    except SansqritError as exc:
        raise ValidationError(f"{format} cannot carry this program: {exc}", details={"constructs": used}) from exc
    checked = None
    if format in {"sqir", "sq", "qasm2", "qasm3"} and c.n_qubits <= 5 and c.n_clbits <= 6 and len(c) <= 300 and c.num_parameters <= 1:
        from .compiler import decompile
        back = decompile(payload)
        try:
            checked = same_circuit(plain, back)
        except ResourceLimitExceeded:
            checked = None  # too large to compare exactly
        if checked is False:
            raise ValidationError(f"the {format} text does not read back as the same program")
    return {"format": format, "payload": payload, "constructs": used, "losses": losses, "read_back": checked}


def compile_stack(circuit: CircuitIR, device: DeviceProfile | None = None, *, passes: Iterable[str | StackPass] | None = None, seed: int = 0) -> TargetArtifact:
    """Run the stack. Without a device the circuit is only simplified; ``passes`` replaces the default order."""
    source = _copy_validated(circuit)
    if len(source) > MAX_OPERATIONS:
        raise ResourceLimitExceeded(f"at most {MAX_OPERATIONS} operations")
    if device is not None and source.n_qubits > device.qubits:
        raise ValidationError("the circuit is wider than the device")
    names = DEFAULT if passes is None else tuple(passes)
    if device is None and passes is None:
        names = ("two_qubit", "cancel", "fuse", "cancel")
    unknown = [p for p in names if isinstance(p, str) and p not in PASSES]
    if unknown:
        raise ValidationError(f"unknown passes {unknown}; choose from {', '.join(PASSES)}")
    work = Work([Unit(i, frozenset([k])) for k, i in enumerate(source)], source.n_qubits, source.n_clbits, source.global_phase, device)
    trace = StackManager([PASSES[p] if isinstance(p, str) else p for p in names], seed=seed).run(work)
    if device is not None and passes is None and not {"native", "scheduled"} <= work.properties:
        raise ValidationError("the program is not ready for the device")
    same = list(range(source.n_qubits))
    timed = "scheduled" in work.properties
    return TargetArtifact(source, work.circuit(), tuple(tuple(sorted(u.origins)) for u in work.units), dict(sorted(work.removed.items())), tuple(work.facts.get("initial_layout", same)),
                          tuple(work.facts.get("final_layout", same)), tuple(work.facts["schedule"]) if timed else None, work.facts.get("duration_seconds") if timed else None, device.name if device else None, tuple(trace))


__all__ = ["StackPass", "StackManager", "TargetArtifact", "PROPERTIES", "PASSES", "compile_stack", "export_report"]
