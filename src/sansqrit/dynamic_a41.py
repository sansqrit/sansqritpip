"""Validate a dynamic circuit (measurements in the middle, reset, branches, loops) for a device (roadmap GL-102).

    device = DynamicDevice("d", 5, coupling=((0, 1), (1, 2)), loops=False, max_condition_bits=1)
    report = validate_dynamic(program_or_circuit, device)
    report["conforms"], report["violations"], report["warnings"], report["round_trip"]

``violations`` are things the device cannot do; ``warnings`` are things that are probably mistakes (a condition on a bit that
nothing has written, a loop that cannot change its own condition). ``round_trip`` writes the program as OpenQASM 3 and as QIR,
reads each back and compares the exact outcomes (up to 6 qubits). The device description is yours; no device is asked.
The features follow OpenQASM 3 (Cross et al., arXiv 2104.14722).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .controlflow_a23 import For, If, Program, While, execute_graph, interpret, lower, program_from_qasm3, program_to_qasm3
from .errors import FeatureNotAvailableError, ValidationError
from .interop import as_ir

__all__ = ["DynamicDevice", "dynamic_features", "validate_dynamic"]


@dataclass(frozen=True)
class DynamicDevice:
    """``gates=None`` allows every gate and ``coupling=None`` every pair. ``max_depth`` counts blocks inside blocks."""

    name: str
    qubits: int
    clbits: int = 4096
    gates: frozenset[str] | None = None
    coupling: tuple[tuple[int, int], ...] | None = None
    mid_circuit_measurement: bool = True
    reset: bool = True
    conditional: bool = True
    else_branches: bool = True
    loops: bool = True
    max_condition_bits: int = 64
    max_depth: int = 8

    def __post_init__(self) -> None:
        if self.gates is not None:
            object.__setattr__(self, "gates", frozenset(self.gates))
        if self.coupling is not None:
            object.__setattr__(self, "coupling", tuple(tuple(e) for e in self.coupling))
        if not self.name or any(type(v) is not int or v < 0 for v in (self.qubits, self.clbits, self.max_condition_bits, self.max_depth)) or self.qubits < 1:
            raise ValidationError("a device has a name, at least one qubit and limits that are whole numbers")


def _program(source) -> Program:
    return source if isinstance(source, Program) else Program.from_circuit(as_ir(source))


def dynamic_features(source) -> dict[str, Any]:
    """What the program uses, and the places that look like mistakes."""
    p = _program(source)
    f: dict[str, Any] = {"mid_circuit_measurement": False, "reset": False, "conditional": False, "else_branches": False, "loops": False,
                         "condition_bits": 0, "depth": 0, "gates": set(), "pairs": set(), "warnings": []}
    measured: set[int] = set()

    def reads(condition, written, where) -> None:
        bits = set(condition.uses())
        f["conditional"] = True
        f["condition_bits"] = max(f["condition_bits"], len(bits))
        for b in sorted(bits - written):
            f["warnings"].append(f"{where} reads classical bit {b}, which nothing has written; it is 0")

    def walk(body, written: set[int], depth: int) -> set[int]:
        f["depth"] = max(f["depth"], depth)
        for node in body:
            if isinstance(node, If):
                reads(node.condition, written, "an if")
                f["else_branches"] |= bool(node.otherwise)
                written = walk(node.then, set(written), depth + 1) | walk(node.otherwise, set(written), depth + 1)
            elif isinstance(node, While):
                inside = _written(node.body)
                reads(node.condition, written | inside, "a while")  # "repeat until" loops test a bit that the body writes
                f["loops"] = True
                if not set(node.condition.uses()) & inside:
                    f["warnings"].append(f"a while never writes a bit of its condition: it runs not at all or {node.max_iterations} times")
                written = walk(node.body, set(written), depth + 1)
                walk(node.body, set(written), depth + 1)  # a second round sees qubits reused after their measurement
            elif isinstance(node, For):
                f["loops"] = True
                written = walk(node.body, written, depth + 1)
                walk(node.body, set(written), depth + 1)
            else:
                for i in node:
                    if i.name == "barrier":
                        continue
                    if measured & set(i.qubits) and i.name != "measure":
                        f["mid_circuit_measurement"] = True
                    if i.condition is not None:
                        f["conditional"] = True
                        f["condition_bits"] = max(f["condition_bits"], 1)
                        if i.condition[0] not in written:
                            f["warnings"].append(f"a gate is conditioned on classical bit {i.condition[0]}, which nothing has written; it is 0")
                    if i.name == "measure":
                        measured.update(i.qubits)
                        written = written | set(i.clbits)
                    elif i.name == "reset":
                        f["reset"] = True
                    else:
                        f["gates"].add(i.name)
                        if len(i.qubits) > 1:
                            f["pairs"].add(tuple(sorted(i.qubits)))
        return written

    walk(p.body, set(), 0)
    return f


def _written(body) -> set[int]:
    out: set[int] = set()
    for node in body:
        if isinstance(node, If):
            out |= _written(node.then) | _written(node.otherwise)
        elif isinstance(node, (While, For)):
            out |= _written(node.body)
        else:
            out |= {b for i in node if i.name == "measure" for b in i.clbits}
    return out


def _round_trips(p: Program, tolerance: float) -> dict[str, str]:
    """``"equal"``, ``"different: ..."`` or ``"not compared: ..."`` for each format."""
    out: dict[str, str] = {}
    if p.n_qubits > 6:
        return dict.fromkeys(("openqasm3", "qir"), "not compared: the exact comparison is limited to 6 qubits")
    reference = interpret(p)
    try:
        back = interpret(program_from_qasm3(program_to_qasm3(p)))
        off = reference.distance(back)
        out["openqasm3"] = "equal" if off <= tolerance else f"different: {off:.3g}"
    except FeatureNotAvailableError as e:
        out["openqasm3"] = f"not compared: {e}"
    try:
        from .qir_a29 import from_qir, to_qir
        program = from_qir(to_qir(p, profile="adaptive"))
        run = execute_graph(program.graph).probabilities()
        results = [r for r, _ in program.outputs]
        labels = [int(label[2:-1]) for _, label in program.outputs]
        want, got = {}, {}
        for key, q in reference.probabilities().items():
            name = tuple(key[::-1][b] for b in labels)
            want[name] = want.get(name, 0.0) + q
        for key, q in run.items():
            name = tuple(key[::-1][r] for r in results)
            got[name] = got.get(name, 0.0) + q
        off = max((abs(want.get(k, 0.0) - got.get(k, 0.0)) for k in want.keys() | got.keys()), default=0.0)
        out["qir"] = "equal" if off <= tolerance else f"different: {off:.3g}"
    except FeatureNotAvailableError as e:
        out["qir"] = f"not compared: {e}"
    return out


def validate_dynamic(source, device: DynamicDevice, *, round_trip: bool = True, tolerance: float = 1e-9) -> dict[str, Any]:
    """All violations and warnings of a program or circuit on a device; nothing is changed or left out."""
    p = _program(source)
    if isinstance(source, Program):
        p = source
    lower(p)  # the program's own checks: indices, loop bounds, parameters
    f = dynamic_features(p)
    violations = []
    if p.n_qubits > device.qubits:
        violations.append(f"{p.n_qubits} qubits are needed, the device has {device.qubits}")
    if p.n_clbits > device.clbits:
        violations.append(f"{p.n_clbits} classical bits are needed, the device has {device.clbits}")
    for name, what in (("mid_circuit_measurement", "measurement in the middle of the circuit"), ("reset", "reset"),
                       ("conditional", "conditions"), ("else_branches", "else branches"), ("loops", "loops")):
        if f[name] and not getattr(device, name):
            violations.append(f"the device has no {what}")
    if f["condition_bits"] > device.max_condition_bits:
        violations.append(f"a condition reads {f['condition_bits']} bits, the device {device.max_condition_bits}")
    if f["depth"] > device.max_depth:
        violations.append(f"blocks are nested {f['depth']} deep, the device allows {device.max_depth}")
    if device.gates is not None and f["gates"] - device.gates:
        violations.append(f"the device has no instruction for {sorted(f['gates'] - device.gates)}")
    if device.coupling is not None:
        linked = {tuple(sorted(e)) for e in device.coupling}
        for pair in sorted(f["pairs"]):
            if len(pair) > 2 or pair not in linked:
                violations.append(f"qubits {list(pair)} are not connected")
    return {"device": device.name, "conforms": not violations, "violations": violations, "warnings": sorted(set(f["warnings"])),
            "features": {k: (sorted(v) if isinstance(v, set) else v) for k, v in f.items() if k != "warnings"},
            "round_trip": _round_trips(p, tolerance) if round_trip else {}}
