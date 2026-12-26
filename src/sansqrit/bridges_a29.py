"""Bridges to other compilers: pytket, PyZX, MQT QCEC and Q#.

Each target is an optional package. Nothing is dropped on the way: what a target cannot hold raises an error, and gates it does
not know are rewritten exactly. ``zx_simplify`` and ``check_equivalence`` say how a result was checked.

The Q# package of Microsoft sends usage statistics unless the environment variable ``QDK_PYTHON_TELEMETRY`` is ``none``. Sansqrit
sets it to ``none`` before it loads that package, unless you have set it yourself.
"""
from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np

from .controlflow_a23 import If, Program, While, _parameters, _unroll
from .errors import FeatureNotAvailableError, ResourceLimitExceeded, UnboundParameterError, ValidationError, VerificationError
from .interop import _matrix, _need, as_ir
from .qir_a29 import lower_gates
from .quantum.circuit_ir import CircuitIR

__all__ = ["EquivalenceReport", "SimplifiedCircuit", "check_equivalence", "from_pytket", "from_pyzx", "pytket_report", "run_qir", "run_qsharp", "to_pytket", "to_pyzx", "to_qsharp", "zx_simplify"]


def _load(module: str, extra: str, label: str):
    from .errors import QuantumError
    try:
        return _need(module, extra, label)
    except QuantumError as e:
        raise FeatureNotAvailableError(str(e)) from e


def _bound(circuit) -> CircuitIR:
    c = as_ir(circuit)
    if not c.is_bound():
        raise UnboundParameterError("give every parameter a value before exporting")
    return c


# ----------------------------------------------------------------------------- pytket
_TKET = {"I": "noop", "X": "X", "Y": "Y", "Z": "Z", "H": "H", "S": "S", "Sdg": "Sdg", "T": "T", "Tdg": "Tdg", "SX": "SX", "SXdg": "SXdg", "Rx": "Rx", "Ry": "Ry", "Rz": "Rz",
         "Phase": "U1", "U1": "U1", "U2": "U2", "U3": "U3", "CNOT": "CX", "CZ": "CZ", "CY": "CY", "CH": "CH", "CSX": "CSX", "SWAP": "SWAP", "iSWAP": "ISWAPMax", "CRx": "CRx",
         "CRy": "CRy", "CRz": "CRz", "CP": "CU1", "RXX": "XXPhase", "RYY": "YYPhase", "RZZ": "ZZPhase", "Toffoli": "CCX", "Fredkin": "CSWAP", "MCX": "CnX", "MCZ": "CnZ"}
_FROM_TKET = {v: k for k, v in _TKET.items() if k not in {"U1"}}


def to_pytket(circuit):
    """Exact ``pytket.Circuit``, global phase, measurement, reset and conditions on one bit included."""
    c = _bound(circuit)
    tk = _load("pytket", "pytket", "pytket")
    from pytket.circuit import OpType, Unitary1qBox, Unitary2qBox, Unitary3qBox
    out = tk.Circuit(c.n_qubits, c.n_clbits, name=c.name)
    out.add_phase(c.global_phase / math.pi)
    boxes = {1: Unitary1qBox, 2: Unitary2qBox, 3: Unitary3qBox}
    for i in c:
        q, when = list(i.qubits), {} if i.condition is None else {"condition_bits": [i.condition[0]], "condition_value": i.condition[1]}
        if i.name == "measure":
            for a, b in zip(q, i.clbits):
                out.Measure(a, b, **when)
        elif i.name == "reset":
            for a in q:
                out.add_gate(OpType.Reset, [], [a], **when)
        elif i.name == "barrier":
            if when:
                raise FeatureNotAvailableError("a barrier with a condition cannot be exported")
            out.add_barrier(q)
        elif i.name in _TKET:
            out.add_gate(getattr(OpType, _TKET[i.name]), [p / math.pi for p in i.numeric_params()], q, **when)
        elif len(q) in boxes:
            box = boxes[len(q)](_matrix(i))
            out.add_gate(box, q, **when)
        else:
            one = CircuitIR(c.n_qubits, c.n_clbits)
            one.append(i.name, i.qubits, i.numeric_params(), matrix=i.matrix)
            for x in (done := lower_gates(one, {"Ry", "Rz", "CNOT"})):
                out.add_gate(getattr(OpType, _TKET[x.name]), [p / math.pi for p in x.numeric_params()], list(x.qubits), **when)
            if not when:
                out.add_phase(done.global_phase / math.pi)
    return out


def from_pytket(circuit) -> CircuitIR:
    """Import a pytket circuit. Unknown unitary gates become matrices; implicit wire swaps become SWAP gates."""
    _load("pytket", "pytket", "pytket")
    from pytket.circuit import Conditional, OpType
    tk = circuit.copy()
    if tk.is_symbolic():
        raise UnboundParameterError("give every pytket symbol a value before the import")
    tk.replace_implicit_wire_swaps()
    qubits = {q: k for k, q in enumerate(tk.qubits)}
    bits = {b: k for k, b in enumerate(tk.bits)}
    if not qubits:
        raise ValidationError("the pytket circuit has no qubits")
    out = CircuitIR(len(qubits), len(bits), name=tk.name or "circuit", global_phase=float(tk.phase) * math.pi)
    for cmd in tk.get_commands():
        op, args, condition = cmd.op, list(cmd.args), None
        if isinstance(op, Conditional):
            if op.width != 1:
                raise FeatureNotAvailableError("only conditions on one bit can be imported")
            condition, args, op = (bits[args[0]], int(op.value)), args[1:], op.op
        q = [qubits[a] for a in args if a in qubits]
        b = [bits[a] for a in args if a in bits]
        name = op.type.name
        if op.type == OpType.Measure:
            out.append("measure", q, clbits=b, condition=condition)
        elif op.type in {OpType.Reset, OpType.Barrier}:
            out.append(name.lower(), q, condition=condition)
        elif b:
            raise FeatureNotAvailableError(f"the classical operation {name} cannot be imported")
        elif op.type == OpType.Phase:
            if condition is None:  # below a condition it cannot be observed
                out.global_phase += float(op.params[0]) * math.pi
        elif name in _FROM_TKET and (name not in {"CnX", "CnZ"} or len(q) > 1):
            out.append(_FROM_TKET[name], q, [float(p) * math.pi for p in op.params], condition=condition)
        elif len(q) <= 6:
            try:
                m = op.get_unitary()
            except Exception as e:
                raise FeatureNotAvailableError(f"the pytket operation {name} has no matrix") from e
            out.append("unitary", q, matrix=m, condition=condition, label=name)
        else:
            raise FeatureNotAvailableError(f"the pytket operation {name} on {len(q)} qubits cannot be imported")
    return out


def pytket_report(circuit, *, gates=None, connected=None, max_qubits: int | None = None, feedforward: bool = True) -> dict[str, bool]:
    """pytket's own verdict on whether a circuit fits a device: gate names (pytket spelling), connected pairs, size and use of conditions."""
    _load("pytket", "pytket", "pytket")
    from pytket import predicates as P
    from pytket.architecture import Architecture
    from pytket.circuit import OpType
    c = circuit if type(circuit).__module__.startswith("pytket") else to_pytket(circuit)
    checks: dict[str, Any] = {"no_symbols": P.NoSymbolsPredicate()}
    if gates is not None:
        unknown = [g for g in gates if not hasattr(OpType, g)]
        if unknown:
            raise ValidationError(f"pytket has no operation named {unknown[0]!r}")
        checks["gate_set"] = P.GateSetPredicate({getattr(OpType, g) for g in gates} | {OpType.Measure, OpType.Barrier})
    if connected is not None:
        checks["connectivity"] = P.ConnectivityPredicate(Architecture([tuple(e) for e in connected]))
        c = c.copy()
        from pytket.circuit import Node
        c.rename_units({q: Node(k) for k, q in enumerate(c.qubits)})
    if max_qubits is not None:
        checks["qubits"] = P.MaxNQubitsPredicate(max_qubits)
    if not feedforward:
        checks["no_feedforward"] = P.NoClassicalControlPredicate()
        checks["no_mid_measurement"] = P.NoMidMeasurePredicate()
    out = {k: bool(p.verify(c)) for k, p in checks.items()}
    return {**out, "fits": all(out.values())}


# ------------------------------------------------------------------------------- PyZX
_ZX_FIXED = {"Z": Fraction(1), "S": Fraction(1, 2), "Sdg": Fraction(3, 2), "T": Fraction(1, 4), "Tdg": Fraction(7, 4)}
_ZX_ALLOWED = {*_ZX_FIXED, "I", "X", "H", "Rz", "Ry", "Rx", "Phase", "CNOT", "CZ", "SWAP", "Toffoli", "CCZ"}


def _turn(angle: float) -> Fraction:
    """angle/pi as a fraction. Values within rounding of a simple fraction become that fraction, others keep all their digits."""
    x = angle / math.pi
    simple = Fraction(x).limit_denominator(1024)
    return simple if abs(float(simple) - x) <= 4e-16 * max(1.0, abs(x)) else Fraction(x)


def to_pyzx(circuit):
    """``pyzx.Circuit`` of a circuit made of gates only. PyZX circuits have no global phase, so it is not carried over."""
    c = _bound(circuit)
    zx = _load("pyzx", "pyzx", "PyZX")
    if any((not i.is_gate and i.name != "barrier") or i.condition is not None for i in c):
        raise FeatureNotAvailableError("PyZX takes gates only; zx_simplify keeps measurements, resets and conditions in place")
    out = zx.Circuit(c.n_qubits)
    for i in lower_gates(c, _ZX_ALLOWED):
        q = i.qubits
        if i.name in {"I", "barrier"}:
            continue
        if i.name in _ZX_FIXED:
            out.add_gate("ZPhase", q[0], phase=_ZX_FIXED[i.name])
        elif i.name in {"Rz", "Phase"}:
            out.add_gate("ZPhase", q[0], phase=_turn(i.params[0]))
        elif i.name == "Rx":
            out.add_gate("XPhase", q[0], phase=_turn(i.params[0]))
        elif i.name == "X":
            out.add_gate("NOT", q[0])
        elif i.name == "Ry":  # S . Rx . Sdg
            out.add_gate("ZPhase", q[0], phase=Fraction(3, 2))
            out.add_gate("XPhase", q[0], phase=_turn(i.params[0]))
            out.add_gate("ZPhase", q[0], phase=Fraction(1, 2))
        else:
            out.add_gate({"H": "HAD", "CNOT": "CNOT", "CZ": "CZ", "SWAP": "SWAP", "Toffoli": "TOF", "CCZ": "CCZ"}[i.name], *q)
    return out


def from_pyzx(circuit) -> CircuitIR:
    """Import a ``pyzx.Circuit``; the result is right up to a global phase, which PyZX does not record."""
    _load("pyzx", "pyzx", "PyZX")
    out = CircuitIR(circuit.qubits)
    named = {Fraction(1): "Z", Fraction(1, 2): "S", Fraction(3, 2): "Sdg", Fraction(1, 4): "T", Fraction(7, 4): "Tdg"}
    todo = list(circuit.gates)
    basic = {"ZPhase", "XPhase", "Z", "S", "T", "NOT", "HAD", "CNOT", "CZ", "SWAP", "Tofolli", "CCZ"}
    for g in todo:
        kind = type(g).__name__
        if kind not in basic:
            try:
                parts = g.to_basic_gates()
            except Exception as e:
                raise FeatureNotAvailableError(f"the PyZX gate {kind} cannot be imported") from e
            if any(type(x).__name__ not in basic for x in parts):
                raise FeatureNotAvailableError(f"the PyZX gate {kind} cannot be imported")
        else:
            parts = [g]
        for x in parts:
            kind = type(x).__name__
            if kind in {"ZPhase", "Z", "S", "T"}:
                f = Fraction(x.phase) % 2
                if f:
                    out.append(*((named[f], [x.target]) if f in named else ("Rz", [x.target], [float(f if f <= 1 else f - 2) * math.pi])))
            elif kind in {"XPhase", "NOT"}:
                f = Fraction(x.phase) % 2 if kind == "XPhase" else Fraction(1)
                if f:
                    out.append(*(("X", [x.target]) if f == 1 else ("Rx", [x.target], [float(f if f <= 1 else f - 2) * math.pi])))
            elif kind == "HAD":
                out.h(x.target)
            elif kind in {"CNOT", "CZ", "SWAP"}:
                out.append(kind, [x.control, x.target])
            else:
                out.append({"Tofolli": "Toffoli", "CCZ": "CCZ"}[kind], [x.ctrl1, x.ctrl2, x.target])
    return out


@dataclass
class SimplifiedCircuit:
    """Result of ``zx_simplify``. ``regions`` lists for each stretch of gates its costs before and after, and how it was checked."""

    source: CircuitIR
    circuit: CircuitIR
    regions: list[dict[str, Any]] = field(default_factory=list)

    @property
    def verification(self) -> str:
        """The weakest check among the regions that were changed."""
        kinds = {r["check"] for r in self.regions if r["changed"]}
        return "unchanged" if not kinds else "qcec" if "qcec" in kinds else "exact"


def _cost(c: CircuitIR) -> dict[str, int]:
    """T count and wide gates after Toffoli gates are counted as seven T gates and six CNOT gates."""
    t = wide = 0
    for i in c:
        if i.name in {"T", "Tdg"}:
            t += 1
        elif i.name in {"Toffoli", "CCZ"}:
            t, wide = t + 7, wide + 6
        elif i.name == "SWAP":
            wide += 3
        elif len(i.qubits) == 2 and i.is_gate:
            wide += 1
        elif i.name in {"Rz", "Rx", "Ry", "Phase"}:
            t += not float(i.params[0] / (math.pi / 2)).is_integer()
    return {"non_clifford": t, "two_qubit": wide, "gates": sum(i.is_gate for i in c)}


def zx_simplify(circuit, *, method: str = "extract", goal: str = "non_clifford", exact_qubits: int = 8, timeout: float = 30.0) -> SimplifiedCircuit:
    """Simplify the gates of a circuit with the ZX calculus and check every change.

    Measurements, resets, barriers, conditioned and labelled gates stay where they are; the stretches of gates between them are
    simplified one by one. A stretch is replaced only if it becomes cheaper by ``goal`` ("non_clifford" or "two_qubit") and the check
    succeeds: against the full matrix up to ``exact_qubits`` wires (then the global phase is restored too), with MQT QCEC above. If QCEC
    finds no proof within ``timeout`` seconds, the stretch stays as it was and its entry in ``regions`` says so.

    ``method="extract"`` rebuilds the circuit from the reduced diagram and can add two-qubit gates; ``"teleport"`` only moves phases,
    so the two-qubit structure does not get worse.
    """
    if method not in {"extract", "teleport"} or goal not in {"non_clifford", "two_qubit"}:
        raise ValidationError('method is "extract" or "teleport", goal "non_clifford" or "two_qubit"')
    if type(exact_qubits) is not int or not 1 <= exact_qubits <= 10:
        raise ValidationError("exact_qubits must be between 1 and 10")
    c = _bound(circuit)
    zx = _load("pyzx", "pyzx", "PyZX")
    out = CircuitIR(c.n_qubits, c.n_clbits, name=c.name, metadata=dict(c.metadata), global_phase=c.global_phase)
    regions: list[dict[str, Any]] = []

    def flush(run):
        if not run:
            return
        wires = sorted({q for i in run for q in i.qubits})
        small = CircuitIR(len(wires))
        for i in run:
            small.append(i.name, [wires.index(q) for q in i.qubits], i.numeric_params(), matrix=i.matrix)
        plain = lower_gates(small, _ZX_ALLOWED)
        graph = to_pyzx(small).to_graph()
        if method == "extract":
            zx.full_reduce(graph, quiet=True)
            new = zx.extract_circuit(graph).to_basic_gates()
        else:
            new = zx.Circuit.from_graph(zx.teleport_reduce(graph)).to_basic_gates()
        found = from_pyzx(zx.basic_optimization(new).to_basic_gates())
        before, after = _cost(plain), _cost(found)
        order = [goal, "two_qubit" if goal == "non_clifford" else "non_clifford", "gates"]
        better = [after[k] for k in order] < [before[k] for k in order]
        record = {"wires": wires, "before": before, "after": after if better else before, "changed": better, "check": None}
        if better:
            if len(wires) <= exact_qubits:
                a, b = small.unitary_matrix(exact_qubits), found.unitary_matrix(exact_qubits)
                k = np.unravel_index(np.argmax(np.abs(b)), b.shape)
                phase = a[k] / b[k]
                if abs(abs(phase) - 1) > 1e-8 or float(np.abs(a - phase * b).max()) > 1e-8:
                    raise VerificationError("the simplified circuit differs from the original; nothing was changed")
                out.global_phase += float(np.angle(phase))
                record["check"] = "exact"
            else:
                verdict = check_equivalence(small, found, timeout=timeout)
                if verdict.status == "not equivalent":
                    raise VerificationError("the simplified circuit differs from the original; nothing was changed")
                if verdict.status == "equivalent":
                    record["check"] = "qcec"
                else:  # no proof in time: the stretch stays as it was
                    better = False
                    record.update(after=before, changed=False, check=f"not confirmed: {verdict.status}")
        regions.append(record)
        for i in found if better else small:
            out.append(i.name, [wires[q] for q in i.qubits], i.params, matrix=i.matrix)
    run: list = []
    for i in c:
        if i.is_gate and i.condition is None and i.label is None and len(i.qubits) <= 5:
            run.append(i)
            continue
        flush(run)
        run = []
        out.append(i.name, i.qubits, i.numeric_params() if i.params else (), clbits=i.clbits, condition=i.condition, matrix=i.matrix, label=i.label)
    flush(run)
    return SimplifiedCircuit(c, out, regions)


# ------------------------------------------------------------------------------- QCEC
@dataclass(frozen=True)
class EquivalenceReport:
    """``status`` is "equivalent" (up to a global phase), "not equivalent", "probably equivalent" or "timeout".

    "probably equivalent" means that random inputs showed no difference and no proof was found. Only "equivalent" is a proof;
    ``bool(report)`` is true for it alone. QCEC does not compare the global phase.
    """

    status: str
    seconds: float
    details: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.status == "equivalent"


def check_equivalence(a, b, *, timeout: float = 30.0, kill: bool = False, simulations: int = 16) -> EquivalenceReport:
    """Ask MQT QCEC (decision diagrams, ZX calculus and random inputs) whether two circuits of gates do the same.

    The check stops itself after ``timeout`` seconds. ``kill=True`` runs it in another process that is ended at that time, which is
    slower to start but cannot overrun.
    """
    a, b = _bound(a), _bound(b)
    if not isinstance(timeout, (int, float)) or not 0 < timeout <= 86_400 or type(simulations) is not int or not 0 <= simulations <= 10_000:
        raise ValidationError("timeout must be positive and at most a day, simulations between 0 and 10,000")
    if a.n_qubits != b.n_qubits:
        raise ValidationError("the circuits have different numbers of qubits")
    qcec = _load("mqt.qcec", "qcec", "MQT QCEC")
    from mqt.core import load
    keep = {"X", "Y", "Z", "H", "S", "Sdg", "T", "Tdg", "Rx", "Ry", "Rz", "CNOT", "CZ", "SWAP", "Toffoli"}
    texts = []
    for c in (a, b):
        if any((not i.is_gate and i.name != "barrier") or i.condition is not None for i in c):
            raise FeatureNotAvailableError("the equivalence check takes gates only; compare small circuits with measurements with equivalent_instrument")
        low = lower_gates(c, keep)
        text = CircuitIR(low.n_qubits)
        for i in low:
            if i.name not in {"barrier", "I"}:
                text.append(i.name, i.qubits, i.params)
        texts.append(text.to_qasm2())
    import time
    start = time.perf_counter()
    options = {"run_simulation_checker": simulations > 0, "max_sims": max(simulations, 1)}
    if kill:
        try:
            details = dict(qcec.verify_with_hard_timeout(texts[0], texts[1], float(timeout), **options))
        except TimeoutError:
            return EquivalenceReport("timeout", time.perf_counter() - start)
        verdict = str(details.get("equivalence"))
    else:
        result = qcec.verify(load(texts[0]), load(texts[1]), timeout=float(timeout), **options)
        details = result.json()
        details = dict(details) if isinstance(details, dict) else {}
        verdict = str(getattr(result.equivalence, "name", result.equivalence))
    verdict = verdict.rsplit(".", 1)[-1].lower().replace(" ", "_")
    status = {"equivalent": "equivalent", "equivalent_up_to_global_phase": "equivalent", "equivalent_up_to_phase": "probably equivalent", "probably_equivalent": "probably equivalent",
              "not_equivalent": "not equivalent", "probably_not_equivalent": "not proven", "no_information": "timeout"}.get(verdict, "not proven")
    return EquivalenceReport(status, time.perf_counter() - start, details)


# --------------------------------------------------------------------------------- Q#
_QSHARP = {"X": "X", "Y": "Y", "Z": "Z", "H": "H", "S": "S", "Sdg": "Adjoint S", "T": "T", "Tdg": "Adjoint T", "SX": "SX", "Rx": "Rx", "Ry": "Ry", "Rz": "Rz", "CNOT": "CNOT", "CZ": "CZ",
           "CY": "CY", "SWAP": "SWAP", "RXX": "Rxx", "RYY": "Ryy", "RZZ": "Rzz", "Toffoli": "CCNOT"}


def to_qsharp(source, *, name: str = "Main") -> str:
    """Q# source of a circuit or a ``Program``, loops that wait for measurements included.

    The operation returns the classical bits, bit 0 first. The global phase is left out, because it cannot be observed.
    """
    if not isinstance(name, str) or not name.isidentifier():
        raise ValidationError("the operation needs a plain name")
    p = source if isinstance(source, Program) else Program.from_circuit(as_ir(source))
    body = _unroll(p.body)
    if _parameters(body):
        raise UnboundParameterError("give every parameter a value before exporting")
    lines = [f"operation {name}() : Result[] {{", f"    use q = Qubit[{p.n_qubits}];", f"    mutable c = [Zero, size = {p.n_clbits}];"]
    loops = 0

    def text(cond) -> str:
        if cond.op == "eq":
            return " and ".join(f"c[{b}] == {'One' if cond.value >> k & 1 else 'Zero'}" for k, b in enumerate(cond.bits))
        parts = [f"({text(a)})" for a in cond.args]
        return "not " + parts[0] if cond.op == "not" else f" {cond.op} ".join(parts)

    def walk(nodes, pad):
        nonlocal loops
        for node in nodes:
            if isinstance(node, If):
                lines.append(f"{pad}if {text(node.condition)} {{")
                walk(node.then, pad + "    ")
                if node.otherwise:
                    lines.append(f"{pad}}} else {{")
                    walk(node.otherwise, pad + "    ")
                lines.append(f"{pad}}}")
            elif isinstance(node, While):
                loops += 1
                lines.append(f"{pad}mutable k{loops} = 0;")
                k = loops
                lines.append(f"{pad}while {text(node.condition)} {{")
                lines.append(f"{pad}    if k{k} == {node.max_iterations} {{ fail \"loop bound reached\"; }}")
                lines.append(f"{pad}    set k{k} += 1;")
                walk(node.body, pad + "    ")
                lines.append(f"{pad}}}")
            else:
                for i in lower_gates(node, _QSHARP):
                    if i.name in {"I", "barrier"}:
                        continue
                    inner, close = pad, ""
                    if i.condition is not None:
                        lines.append(f"{pad}if c[{i.condition[0]}] == {'One' if i.condition[1] else 'Zero'} {{")
                        inner, close = pad + "    ", pad + "}"
                    if i.name == "measure":
                        lines.extend(f"{inner}set c w/= {b} <- M(q[{q}]);" for q, b in zip(i.qubits, i.clbits))
                    elif i.name == "reset":
                        lines.extend(f"{inner}Reset(q[{q}]);" for q in i.qubits)
                    else:
                        args = [repr(float(x)) if "." in repr(float(x)) else repr(float(x)).replace("e", ".0e") for x in i.params] + [f"q[{q}]" for q in i.qubits]
                        lines.append(f"{inner}{_QSHARP[i.name]}({', '.join(args)});")
                    if close:
                        lines.append(close)
    walk(body, "    ")
    return "\n".join([*lines, "    ResetAll(q);", "    return c;", "}", ""])


def _qsharp():
    if not {"QDK_PYTHON_TELEMETRY", "QSHARP_PYTHON_TELEMETRY"} & set(os.environ):
        os.environ["QDK_PYTHON_TELEMETRY"] = "none"
    return _load("qsharp", "qsharp", "The Q# package")


def run_qsharp(source, *, shots: int = 1024, seed: int | None = None) -> dict[str, Any]:
    """Compile a circuit or program with Microsoft's Q# compiler and run it on its simulator on this computer."""
    if type(shots) is not int or not 1 <= shots <= 10_000_000:
        raise ValidationError("shots must be between 1 and 10,000,000")
    width = source.n_qubits if isinstance(source, Program) else as_ir(source).n_qubits
    if width > 24:
        raise ResourceLimitExceeded("the Q# run is limited to 24 qubits")
    qs = _qsharp()
    qs.init(target_profile=qs.TargetProfile.Unrestricted)
    try:
        qs.eval(to_qsharp(source))
        # one call holds all runs: with a fixed seed, separate shots of this package would all give the same result
        qs.eval("operation SansqritShots(n : Int) : Result[][] { mutable all = []; for _ in 1..n { set all += [Main()]; } return all; }")
    except qs.QSharpError as e:
        raise ValidationError(f"the Q# compiler refused the program: {str(e)[:300]}") from e
    try:
        if seed is not None:
            qs.set_quantum_seed(seed)
        rows = [row for k in range(0, shots, 10_000) for row in qs.eval(f"SansqritShots({min(10_000, shots - k)})")]
    except qs.QSharpError as e:
        raise ResourceLimitExceeded(f"the Q# program stopped: {str(e)[:300]}") from e
    counts = Counter("".join("1" if r == qs.Result.One else "0" for r in reversed(row)) for row in rows)
    return {"counts": dict(counts), "shots": shots, "backend": "Q# simulator on this computer"}


def run_qir(source, *, shots: int = 1024, seed: int | None = None) -> dict[str, Any]:
    """Run QIR text, or a circuit or program written as QIR, with Microsoft's simulator on this computer.

    Text is first read by ``from_qir``, which refuses what lies outside the two profiles; only then does the other simulator see it.
    """
    from .qir_a29 import from_qir, to_qir
    if type(shots) is not int or not 1 <= shots <= 10_000_000:
        raise ValidationError("shots must be between 1 and 10,000,000")
    text = source if isinstance(source, str) else to_qir(source, profile="adaptive")
    program = from_qir(text)
    if program.graph.n_qubits > 24:
        raise ResourceLimitExceeded("the run is limited to 24 qubits")
    _qsharp()  # sets the telemetry variable before anything of the package is loaded
    simulation = _load("qdk.simulation", "qsharp", "The Q# package")
    try:
        rows = simulation.run_qir(text, shots=shots, seed=seed, type="cpu")
    except Exception as e:  # the package raises its own kinds of errors
        raise ValidationError(f"the QIR simulator refused the program: {str(e)[:300]}") from e
    flat = lambda r: [r] if not isinstance(r, (list, tuple)) else [x for y in r for x in flat(y)]  # noqa: E731
    # a circuit's own bits are named c[0], c[1], ...; bits that are never written are not recorded and stay 0
    places = list(range(len(program.outputs))) if isinstance(source, str) else [int(label[2:-1]) for _, label in program.outputs]
    width = len(places) if isinstance(source, str) else source.n_clbits if isinstance(source, Program) else as_ir(source).n_clbits
    counts: Counter = Counter()
    for row in rows:
        key = ["0"] * width
        for at, x in zip(places, flat(row), strict=True):
            key[width - 1 - at] = "1" if str(x).endswith("One") else "0"
        counts["".join(key)] += 1
    return {"counts": dict(counts), "shots": shots, "backend": "QIR simulator of the QDK on this computer"}
