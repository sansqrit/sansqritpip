"""QIR for a named target: translate, validate, check conformance with a device description and round trip (V2-010, GL-108).

    build = qir_adapt(circuit, target="helios")      # gates rewritten to what the target takes; every validator that can run, runs
    build.text, build.bitcode, build.checks
    device = QirDevice("line-5", 5, coupling=((0, 1), (1, 2), (2, 3), (3, 4)))
    check_conformance(build.text, device)            # every point where the program does not fit
    qir_round_trip(circuit, device)                  # route, translate, export, check, read back, compare distributions

Targets: ``"base"`` and ``"adaptive"`` are the profiles of the QIR specification (github.com/qir-alliance/qir-spec);
``"helios"`` is the adaptive profile with the instructions that Quantinuum's validator ``qir-qis`` accepts.

Validators: ``sansqrit`` (the profile checker of ``qir_a29``), ``llvm`` (LLVM's verifier, needs ``pyqir``) and ``qir-qis``
(Quantinuum's checker for Helios programs, needs that package). A validator whose package is missing is reported as not run.
A device description is what you write down; no device and no service is asked.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from .interop import as_ir
from .quantum.circuit_ir import CircuitIR

__all__ = ["QirBuild", "QirDevice", "check_conformance", "qir_adapt", "qir_round_trip"]

_ALL = frozenset("X Y Z H S Sdg T Tdg Rx Ry Rz CNOT CZ SX CY SWAP RXX RYY RZZ Toffoli".split())
TARGET_GATES = {
    "base": frozenset("X Y Z H S Sdg T Tdg Rx Ry Rz CNOT CZ".split()),
    "adaptive": frozenset("X Y Z H S Sdg T Tdg Rx Ry Rz CNOT CZ".split()),
    "helios": frozenset("X Y Z H S Sdg T Tdg Rx Ry Rz CNOT CZ RZZ Toffoli".split()),
}


@dataclass(frozen=True)
class QirDevice:
    """What a device takes. ``coupling=None`` means that every pair of qubits is connected."""

    name: str
    qubits: int
    profile: str = "adaptive"
    gates: frozenset[str] = TARGET_GATES["adaptive"]
    coupling: tuple[tuple[int, int], ...] | None = None
    max_results: int = 1 << 16
    reset: bool = True
    mid_circuit_measurement: bool = True
    branches: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "gates", frozenset(self.gates))
        if not self.name or type(self.qubits) is not int or self.qubits < 1 or type(self.max_results) is not int or self.max_results < 0:
            raise ValidationError("a device has a name, at least one qubit and a number of results")
        if self.profile not in ("base", "adaptive"):
            raise ValidationError('the profile of a device is "base" or "adaptive"')
        if not self.gates <= _ALL:
            raise ValidationError(f"QIR has no instruction for {sorted(self.gates - _ALL)}")
        if self.coupling is not None:
            object.__setattr__(self, "coupling", tuple(tuple(e) for e in self.coupling))
            if any(len(e) != 2 or e[0] == e[1] or not all(type(q) is int and 0 <= q < self.qubits for q in e) for e in self.coupling):
                raise ValidationError("a coupling is a pair of two different qubits of the device")


@dataclass
class QirBuild:
    target: str
    text: str
    bitcode: bytes | None
    checks: dict[str, str] = field(default_factory=dict)


def _validate(text: str, target: str) -> tuple[bytes | None, dict[str, str]]:
    from . import qir_a29
    checks: dict[str, str] = {}
    qir_a29.check_qir(text)
    checks["sansqrit"] = "passed"
    bitcode = None
    try:
        qir_a29.verify_qir(text)
        module = qir_a29._module(text)
        bitcode = module.bitcode
        checks["llvm"] = "passed"
    except FeatureNotAvailableError as e:
        checks["llvm"] = f"not run: {e}"
    try:
        import qir_qis
    except ImportError:
        checks["qir-qis"] = "not run: the package qir-qis is not installed"
    else:
        if target != "helios":
            checks["qir-qis"] = "not run: it checks programs for Helios"
        elif bitcode is None:
            checks["qir-qis"] = "not run: it needs bitcode, which needs pyqir"
        else:
            try:
                qir_qis.validate_qir(bitcode)
            except (qir_qis.ValidationError, qir_qis.CompilerError) as e:
                raise VerificationError(f"qir-qis refuses the program: {e}") from e
            checks["qir-qis"] = "passed"
    return bitcode, checks


def qir_adapt(source, *, target: str = "adaptive", require: tuple[str, ...] = ()) -> QirBuild:
    """QIR text and bitcode for a target. ``require`` names validators that must have run and passed."""
    from . import qir_a29
    if target not in TARGET_GATES:
        raise ValidationError(f"the target is one of {sorted(TARGET_GATES)}")
    unknown = set(require) - {"sansqrit", "llvm", "qir-qis"}
    if unknown:
        raise ValidationError(f"there is no validator {sorted(unknown)}")
    program = _lowered(source, TARGET_GATES[target])
    text = qir_a29.to_qir(program, profile="base" if target == "base" else "adaptive")
    wider = {g for g in _used_gates(qir_a29.from_qir(text).graph) if g not in TARGET_GATES[target]}
    if wider:
        raise FeatureNotAvailableError(f"the target {target} has no instruction for {sorted(wider)}")
    bitcode, checks = _validate(text, target)
    missing = [name for name in require if checks[name] != "passed"]
    if missing:
        raise FeatureNotAvailableError("; ".join(f"{m}: {checks[m]}" for m in missing))
    return QirBuild(target, text, bitcode, checks)


def _lowered(source, gates):
    """A circuit with only these gates. Programs with branches are passed on; their gates are checked after export."""
    from .controlflow_a23 import Program
    from .qir_a29 import lower_gates
    if isinstance(source, Program):
        return source
    return lower_gates(source, gates)


def _used_gates(graph) -> set[str]:
    return {i.name for b in graph.blocks for i in b.section if i.is_gate}


def check_conformance(text: str, device: QirDevice) -> dict[str, Any]:
    """Every point where the QIR program does not fit the device. A text that is not valid QIR of a profile raises."""
    from . import qir_a29
    program = qir_a29.from_qir(text)
    graph = program.graph
    violations: list[str] = []
    if program.profile.startswith("adaptive") and device.profile == "base":
        violations.append("the program is of the adaptive profile, the device takes the base profile only")
    if graph.n_qubits > device.qubits:
        violations.append(f"{graph.n_qubits} qubits are needed, the device has {device.qubits}")
    if graph.n_clbits > device.max_results:
        violations.append(f"{graph.n_clbits} results are needed, the device keeps {device.max_results}")
    if len(graph.blocks) > 1 and not device.branches:
        violations.append("the program branches, the device does not")
    linked = None if device.coupling is None else {frozenset(e) for e in device.coupling}
    seen: set[str] = set()
    for block in graph.blocks:
        measured: set[int] = set()
        for i in block.section:
            if i.name == "reset" and not device.reset:
                seen.add("the device has no reset")
            elif i.name == "measure":
                measured.update(i.qubits)
                continue
            elif i.is_gate and i.name not in device.gates:
                seen.add(f"the device has no instruction for {i.name}")
            if i.is_gate and linked is not None and len(i.qubits) > 1:
                if len(i.qubits) > 2:
                    seen.add(f"{i.name} acts on more than two qubits of a device with limited connections")
                elif frozenset(i.qubits) not in linked:
                    seen.add(f"qubits {sorted(i.qubits)} are not connected")
            if not device.mid_circuit_measurement and measured & set(i.qubits):
                seen.add("a qubit is used after it was measured, which the device does not allow")
    violations += sorted(seen)
    return {"device": device.name, "profile": program.profile, "qubits": graph.n_qubits, "results": graph.n_clbits,
            "instructions": sorted(_used_gates(graph)), "conforms": not violations, "violations": violations}


def _distribution(circuit: CircuitIR, max_qubits: int) -> dict[str, float]:
    """Exact probabilities of the measured classical bits, the lowest bit on the right."""
    from .controlflow_a23 import Program, execute_graph, lower
    measured = sorted({b for i in circuit if i.name == "measure" for b in i.clbits})
    out: dict[str, float] = {}
    for key, p in execute_graph(lower(Program.from_circuit(circuit)), max_qubits=max_qubits).probabilities().items():
        bits = key[::-1]
        name = "".join(bits[b] for b in reversed(measured))
        out[name] = out.get(name, 0.0) + p
    return out


def qir_round_trip(source, device: QirDevice, *, threshold: float = 1e-9, max_qubits: int = 8) -> dict[str, Any]:
    """Route and translate for the device, export, check, read back and compare the exact distribution with the source's.

    ``threshold`` is the allowed total variation distance. The circuit needs measurements and at most ``max_qubits`` qubits."""
    from . import qir_a29
    from .routing_a22 import sabre_route
    c = as_ir(source)
    if not 0 <= threshold < 1:
        raise ValidationError("the threshold lies between 0 and 1")
    if not any(i.name == "measure" for i in c):
        raise ValidationError("without measurements there is no result to compare")
    if c.n_qubits > max_qubits:
        raise ResourceLimitExceeded(f"the comparison is exact and limited to {max_qubits} qubits")
    if c.n_qubits > device.qubits:
        raise ResourceLimitExceeded(f"the circuit has {c.n_qubits} qubits, the device {device.qubits}")
    # RZZ survives routing as one gate when the device has it
    placed = _lowered(c, device.gates)
    swaps = 0
    if device.coupling is not None:
        routed = sabre_route(placed, device.coupling, width=device.qubits)
        swaps = routed.swaps
        placed = _lowered(routed.circuit, device.gates)
    profile = device.profile
    text = qir_a29.to_qir(placed, profile=profile)
    report = check_conformance(text, device)
    if not report["conforms"]:
        raise VerificationError("after translation the program still does not fit: " + "; ".join(report["violations"]))
    reference = _distribution(c, max_qubits)
    back = qir_a29.from_qir(text).probabilities(max_qubits=max(max_qubits, len({q for i in placed for q in i.qubits})))
    distance = 0.5 * sum(abs(reference.get(k, 0.0) - back.get(k, 0.0)) for k in reference.keys() | back.keys())
    if distance > threshold:
        raise VerificationError(f"the program read back differs from the source by {distance:.3g}")
    return {**report, "distance": distance, "threshold": threshold, "swaps": swaps, "text": text}
