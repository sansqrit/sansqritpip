"""Exact interoperability with Qiskit, Cirq, Amazon Braket and PennyLane.

Every exporter accepts a typed :class:`~sansqrit.quantum.circuit_ir.CircuitIR` or a 0.3
``Circuit``. Gates with a native equivalent use it; every other Sansqrit gate is exported as its
exact unitary. Anything a target cannot represent (for example feed-forward in a Braket circuit)
raises :class:`FeatureNotAvailableError`; nothing is dropped.

Wire order: Sansqrit gate matrices take the first listed qubit as the most significant bit. Cirq,
Braket and PennyLane agree; Qiskit is the reverse, so explicit matrices get reversed qubits there.
"""
from __future__ import annotations

import math
from typing import Any, Callable

from .errors import FeatureNotAvailableError, QuantumError

MAX_MATRIX_WIRES = 8


def as_ir(circuit: Any):
    """Typed IR view of a CircuitIR or legacy Circuit."""
    from .quantum.circuit_ir import CircuitIR
    if isinstance(circuit, CircuitIR):
        return circuit
    if hasattr(circuit, "operations") and hasattr(circuit, "n_qubits"):
        return CircuitIR.from_legacy(circuit)
    raise QuantumError("expected a Sansqrit CircuitIR or Circuit with n_qubits")


def _need(module: str, extra: str, label: str):
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise QuantumError(f"{label} is not installed. Install with: pip install sansqrit[{extra}]") from exc


def _matrix(ins):
    from .quantum.simulator import instruction_matrix
    if len(ins.qubits) > MAX_MATRIX_WIRES:
        raise FeatureNotAvailableError(f"{ins.name} on {len(ins.qubits)} wires exceeds the {MAX_MATRIX_WIRES}-wire matrix export bound")
    return instruction_matrix(ins)


def _symbolic(ins) -> bool:
    return bool(ins.parameters)


def _symbols(c, make: Callable[[str], Any]) -> dict[str, Any]:
    names = [p.name for p in c.parameters]
    if len(set(names)) != len(names):
        raise FeatureNotAvailableError("export needs unique parameter names")
    return {n: make(n) for n in names}


def _evaluate(value: Any, symbols: dict[str, Any], functions: dict[str, Callable]) -> Any:
    """Translate a Sansqrit parameter expression into the target SDK's arithmetic."""
    if not hasattr(value, "to_dict"):
        return float(value)

    def walk(node):
        op = node["op"]
        if op == "const":
            return float(node["value"])
        if op == "sym":
            return symbols[node["name"]]
        args = [walk(a) for a in node["args"]]
        if op == "+": return args[0] + args[1]
        if op == "-": return args[0] - args[1]
        if op == "*": return args[0] * args[1]
        if op == "/": return args[0] / args[1]
        if op == "**": return args[0] ** args[1]
        if op in functions:
            return functions[op](args[0]) if not isinstance(args[0], float) else getattr(math, op)(args[0])
        raise FeatureNotAvailableError(f"parameter function {op!r} has no exact export")
    return walk(value.to_dict())


def _terminal_measurements(c, target: str) -> dict[int, int]:
    """Return {clbit: qubit}; refuse dynamic circuits for static targets."""
    if any(i.condition is not None or i.name == "reset" for i in c) or c.has_mid_circuit_measurement():
        raise FeatureNotAvailableError(f"{target} export supports static circuits with terminal measurement only")
    out: dict[int, int] = {}
    seen: set[int] = set()
    for i in c:
        if i.name == "measure":
            for q, b in zip(i.qubits, i.clbits):
                if b in out or q in seen:
                    raise FeatureNotAvailableError(f"{target} export cannot measure a wire or classical bit twice")
                out[b] = q
                seen.add(q)
    return out


# ------------------------------------------------------------------ Qiskit
_QISKIT = {"I": "id", "X": "x", "Y": "y", "Z": "z", "H": "h", "S": "s", "Sdg": "sdg", "T": "t", "Tdg": "tdg", "SX": "sx",
           "SXdg": "sxdg", "Rx": "rx", "Ry": "ry", "Rz": "rz", "Phase": "p", "U1": "p", "U3": "u", "CNOT": "cx", "CZ": "cz",
           "CY": "cy", "CH": "ch", "CSX": "csx", "SWAP": "swap", "iSWAP": "iswap", "DCX": "dcx", "CRx": "crx", "CRy": "cry",
           "CRz": "crz", "CP": "cp", "RXX": "rxx", "RYY": "ryy", "RZZ": "rzz", "RZX": "rzx", "Toffoli": "ccx", "CCZ": "ccz",
           "Fredkin": "cswap", "ECR": "ecr"}
_QISKIT_FUNCS = {**{f: (lambda x, f=f: getattr(x, f)()) for f in ("sin", "cos", "tan", "exp", "log")}, "sqrt": lambda x: x ** 0.5}


def build_qiskit(circuit, after: Callable | None = None):
    """Build the QuantumCircuit; ``after(ins, qc)`` can append channels after each gate."""
    c = as_ir(circuit)
    _need("qiskit", "qiskit", "Qiskit")
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter
    qc = QuantumCircuit(c.n_qubits, c.n_clbits, name=c.name, global_phase=c.global_phase)
    symbols = _symbols(c, Parameter)

    def emit(ins):
        q = list(ins.qubits)
        if ins.name == "measure": qc.measure(q, list(ins.clbits)); return
        if ins.name == "reset": qc.reset(q); return
        if ins.name == "barrier": qc.barrier(q); return
        ps = [_evaluate(p, symbols, _QISKIT_FUNCS) for p in ins.params]
        if ins.name in _QISKIT: getattr(qc, _QISKIT[ins.name])(*ps, *q)
        elif ins.name == "U2": qc.u(math.pi / 2, ps[0], ps[1], q[0])
        elif ins.name == "CU": qc.cu(*ps, 0, *q)
        elif ins.name == "MCX": qc.mcx(q[:-1], q[-1])
        elif ins.name == "MCZ": qc.h(q[-1]); qc.mcx(q[:-1], q[-1]); qc.h(q[-1])
        else: qc.unitary(_matrix(ins).copy(), q[::-1], label=ins.label or ins.name)
        if after: after(ins, qc)
    for ins in c:
        if ins.condition is None:
            emit(ins)
        else:
            with qc.if_test((qc.clbits[ins.condition[0]], ins.condition[1])):
                emit(ins)
    return qc


def to_qiskit(circuit):
    """Exact ``qiskit.QuantumCircuit``: symbolic parameters, measurement, reset and single-bit feed-forward included."""
    return build_qiskit(circuit)


def from_qiskit(qc):
    """Import a Qiskit circuit into typed IR.

    Standard gates keep their names, other unitary gates (up to 8 wires) become explicit matrices, and
    single-bit ``if`` blocks without ``else`` become conditions. Free parameters must be plain
    ``Parameter`` objects. Other control flow, delays and non-unitary instructions are refused.

    ``qiskit.transpile`` may leave the qubits in another order at the end. The result then has
    ``metadata["qiskit_final_index_layout"]``: entry k is the qubit that holds what qubit k held in the circuit given to it.
    """
    _need("qiskit", "qiskit", "Qiskit")
    from qiskit.circuit import Clbit, ControlFlowOp, ParameterExpression
    from qiskit.circuit import Parameter as QParameter
    from .quantum.circuit_ir import CircuitIR
    from .quantum.parameters import Parameter
    names = {v: k for k, v in _QISKIT.items() if k != "U1"}
    names["mcx"] = "MCX"
    symbols: dict[Any, Parameter] = {}

    def param(p):
        if isinstance(p, QParameter):
            return symbols.setdefault(p, Parameter(p.name))
        if isinstance(p, ParameterExpression) and p.parameters:
            raise FeatureNotAvailableError("bind Qiskit parameter expressions before import")
        return float(p)
    if isinstance(qc.global_phase, ParameterExpression) and qc.global_phase.parameters:
        raise FeatureNotAvailableError("symbolic global phase import unsupported")
    out = CircuitIR(qc.num_qubits, qc.num_clbits, name=str(qc.name), global_phase=float(qc.global_phase))

    def load(circ, qmap, cmap, condition):
        for item in circ.data:
            op = item.operation
            q = [qmap[b] for b in item.qubits]
            b = [cmap[x] for x in item.clbits]
            if op.name == "if_else":
                cond = op.condition
                if condition is not None or not isinstance(cond, tuple) or not isinstance(cond[0], Clbit) \
                        or len(op.blocks) != 1:
                    raise FeatureNotAvailableError("only single-bit if blocks without else can be imported")
                body = op.blocks[0]  # its global phase cannot be observed: the bit is classical, so nothing interferes with the other branch
                if any(x.clbits for x in body.data):
                    raise FeatureNotAvailableError("classical writes inside an if block cannot be imported")
                load(body, dict(zip(body.qubits, q)), {}, (cmap[cond[0]], int(cond[1])))
            elif isinstance(op, ControlFlowOp) or op.name == "delay":
                # Operator() would silently turn a delay into an identity, losing its timing.
                raise FeatureNotAvailableError(f"Qiskit instruction {op.name!r} has no typed IR equivalent")
            elif op.name == "measure": out.append("measure", q, clbits=b, condition=condition)
            elif op.name in {"reset", "barrier"}: out.append(op.name, q, condition=condition)
            elif op.name in names and getattr(op, "ctrl_state", None) in (None, 2 ** getattr(op, "num_ctrl_qubits", 0) - 1):
                out.append(names[op.name], q, [param(p) for p in op.params], condition=condition)
            else:
                if len(q) > MAX_MATRIX_WIRES:
                    raise FeatureNotAvailableError(f"Qiskit instruction {op.name!r} is too wide to import as a matrix")
                try:
                    from qiskit.quantum_info import Operator
                    m = Operator(op).data
                except Exception as exc:
                    raise FeatureNotAvailableError(f"Qiskit instruction {op.name!r} is not a bound unitary gate") from exc
                out.append("unitary", q[::-1], matrix=m, label=op.name, condition=condition)
    load(qc, {b: i for i, b in enumerate(qc.qubits)}, {b: i for i, b in enumerate(qc.clbits)}, None)
    layout = getattr(qc, "layout", None)
    if layout is not None:
        final = list(layout.final_index_layout())
        if final != list(range(len(final))):
            out.metadata["qiskit_final_index_layout"] = final
    return out


# ------------------------------------------------------------------ Cirq
def build_cirq(circuit, after: Callable | None = None, readout: dict | None = None):
    """Build a cirq.Circuit; ``after(ins, qubits)`` may return extra operations (noise channels)."""
    c = as_ir(circuit)
    cirq = _need("cirq", "cirq", "Cirq")
    import sympy
    qs = cirq.LineQubit.range(c.n_qubits)
    symbols = _symbols(c, sympy.Symbol)
    fixed = {"I": cirq.I, "X": cirq.X, "Y": cirq.Y, "Z": cirq.Z, "H": cirq.H, "S": cirq.S, "Sdg": cirq.S ** -1, "T": cirq.T,
             "Tdg": cirq.T ** -1, "SX": cirq.X ** 0.5, "SXdg": cirq.X ** -0.5, "CNOT": cirq.CNOT, "CZ": cirq.CZ,
             "SWAP": cirq.SWAP, "iSWAP": cirq.ISWAP, "Toffoli": cirq.CCNOT, "CCZ": cirq.CCZ, "Fredkin": cirq.CSWAP}

    def turn(t):
        return t / sympy.pi if isinstance(t, sympy.Basic) else t / math.pi

    def zpow(t): return cirq.ZPowGate(exponent=turn(t))
    angle = {"Rx": cirq.rx, "Ry": cirq.ry, "Rz": cirq.rz, "Phase": zpow, "U1": zpow,
             "CRx": lambda t: cirq.rx(t).controlled(), "CRy": lambda t: cirq.ry(t).controlled(),
             "CRz": lambda t: cirq.rz(t).controlled(), "CP": lambda t: cirq.CZPowGate(exponent=turn(t)),
             "RXX": lambda t: cirq.XXPowGate(exponent=turn(t), global_shift=-0.5),
             "RYY": lambda t: cirq.YYPowGate(exponent=turn(t), global_shift=-0.5),
             "RZZ": lambda t: cirq.ZZPowGate(exponent=turn(t), global_shift=-0.5)}
    funcs = {f: getattr(sympy, f) for f in ("sin", "cos", "tan", "exp", "log", "sqrt")}
    out = cirq.Circuit()
    if c.global_phase:
        out.append(cirq.global_phase_operation(complex(math.cos(c.global_phase), math.sin(c.global_phase))))
    written: set[int] = set()
    for ins in c:
        if ins.name == "barrier":
            continue
        q = [qs[k] for k in ins.qubits]
        ps = [_evaluate(p, symbols, funcs) for p in ins.params]
        if ins.name == "measure":
            ops = []
            for wire, bit, k in zip(q, ins.clbits, ins.qubits):
                conf = {(0,): readout[k].T} if readout and k in readout else None
                ops.append(cirq.measure(wire, key=f"c{bit}", confusion_map=conf))
        elif ins.name == "reset": ops = [cirq.reset(x) for x in q]
        elif ins.name in fixed: ops = [fixed[ins.name].on(*q)]
        elif ins.name in angle: ops = [angle[ins.name](ps[0]).on(*q)]
        elif ins.name == "MCX": ops = [cirq.X(q[-1]).controlled_by(*q[:-1])]
        elif ins.name == "MCZ": ops = [cirq.Z(q[-1]).controlled_by(*q[:-1])]
        elif _symbolic(ins) and ins.name in {"U2", "U3"}:
            t, a, b = (math.pi / 2, *ps) if ins.name == "U2" else ps
            ops = [zpow(b).on(*q), cirq.ry(t).on(*q), zpow(a).on(*q)]
        elif _symbolic(ins) and ins.name == "CU":
            ops = [angle["CP"](ps[2]).on(*q), angle["CRy"](ps[0]).on(*q), angle["CP"](ps[1]).on(*q)]
        elif _symbolic(ins) and ins.name == "RZX":
            ops = [cirq.H(q[1]), angle["RZZ"](ps[0]).on(*q), cirq.H(q[1])]
        else: ops = [cirq.MatrixGate(_matrix(ins), name=ins.label or ins.name).on(*q)]
        if after and ins.is_gate:
            extra = list(after(ins, q))
            if extra and ins.condition is not None:
                raise FeatureNotAvailableError("Cirq cannot condition a noise channel classically")
            ops += extra
        if ins.condition is not None:
            bit, val = ins.condition
            if bit not in written:  # unwritten classical bits read zero
                if val:
                    continue
            else:
                key = cirq.MeasurementKey(f"c{bit}")
                cond = cirq.KeyCondition(key) if val else cirq.SympyCondition(sympy.Eq(sympy.Symbol(f"c{bit}"), 0))
                ops = [o.with_classical_controls(cond) for o in ops]
        if ins.name == "measure":
            written.update(ins.clbits)
        out.append(ops)
    return out


def to_cirq(circuit):
    """Exact ``cirq.Circuit`` on ``LineQubit(0..n-1)``; classical bit ``k`` is measurement key ``"ck"``.

    Pass ``qubit_order=cirq.LineQubit.range(n)`` when simulating a circuit with idle wires.
    """
    return build_cirq(circuit)


# ------------------------------------------------------------------ Braket
_BRAKET = {"I": "i", "X": "x", "Y": "y", "Z": "z", "H": "h", "S": "s", "Sdg": "si", "T": "t", "Tdg": "ti", "SX": "v", "SXdg": "vi",
           "Rx": "rx", "Ry": "ry", "Rz": "rz", "Phase": "phaseshift", "U1": "phaseshift", "CNOT": "cnot", "CZ": "cz", "CY": "cy",
           "SWAP": "swap", "iSWAP": "iswap", "Toffoli": "ccnot", "Fredkin": "cswap", "CP": "cphaseshift", "RXX": "xx",
           "RYY": "yy", "RZZ": "zz"}


def to_braket(circuit, *, measure: bool = True):
    """Exact ``braket.circuits.Circuit`` for a bound, static circuit; idle wires are kept with identity gates."""
    c = as_ir(circuit)
    circuits = _need("braket.circuits", "braket", "Amazon Braket SDK")
    if not c.is_bound():
        raise FeatureNotAvailableError("bind parameters before Braket export")
    meas = _terminal_measurements(c, "Braket")
    out = circuits.Circuit()
    used = {q for i in c if i.is_gate for q in i.qubits}
    for q in range(c.n_qubits):
        if q not in used:
            out.i(q)
    if c.global_phase:
        out.gphase(c.global_phase)
    for ins in c:
        if not ins.is_gate:
            continue
        if ins.name in _BRAKET: getattr(out, _BRAKET[ins.name])(*ins.qubits, *ins.numeric_params())
        else: out.unitary(matrix=_matrix(ins), targets=list(ins.qubits), display_name=ins.label or ins.name)
    if measure and meas:
        out.measure([meas[b] for b in sorted(meas)])
    return out


# ------------------------------------------------------------------ PennyLane
_PENNYLANE = {"I": "Identity", "X": "PauliX", "Y": "PauliY", "Z": "PauliZ", "H": "Hadamard", "S": "S", "T": "T", "SX": "SX",
              "Rx": "RX", "Ry": "RY", "Rz": "RZ", "Phase": "PhaseShift", "U1": "PhaseShift", "U2": "U2", "U3": "U3",
              "CNOT": "CNOT", "CZ": "CZ", "CY": "CY", "CH": "CH", "SWAP": "SWAP", "iSWAP": "ISWAP", "CRx": "CRX", "CRy": "CRY",
              "CRz": "CRZ", "CP": "ControlledPhaseShift", "RXX": "IsingXX", "RYY": "IsingYY", "RZZ": "IsingZZ",
              "Toffoli": "Toffoli", "CCZ": "CCZ", "Fredkin": "CSWAP"}


def apply_to_pennylane(circuit):
    """Return a quantum function applying the gates in PennyLane.

    Free parameters become positional arguments in ``circuit.parameters`` order and stay differentiable.
    Measurements must be added by the caller; circuits with measurement, reset or conditions are refused.
    """
    c = as_ir(circuit)
    qml = _need("pennylane", "pennylane", "PennyLane")
    if any(not i.is_gate and i.name != "barrier" or i.condition is not None for i in c):
        raise FeatureNotAvailableError("PennyLane export is gate-only; add PennyLane measurements in your QNode")
    order = [p.name for p in c.parameters]
    _symbols(c, str)

    def qfunc(*values):
        if len(values) != len(order):
            raise QuantumError(f"expected {len(order)} parameter values {order}, got {len(values)}")
        symbols = dict(zip(order, values))
        funcs = {f: getattr(qml.math, f) for f in ("sin", "cos", "tan", "exp", "log", "sqrt")}
        if c.global_phase:
            qml.GlobalPhase(-c.global_phase)
        for ins in c:
            q = list(ins.qubits)
            if ins.name == "barrier": qml.Barrier(wires=q); continue
            ps = [_evaluate(p, symbols, funcs) for p in ins.params]
            if ins.name in _PENNYLANE: getattr(qml, _PENNYLANE[ins.name])(*ps, wires=q)
            elif ins.name in {"Sdg", "Tdg", "SXdg"}: qml.adjoint(getattr(qml, ins.name[:-2]))(wires=q[0])
            elif ins.name == "CU":  # three gates that each have a parameter-shift rule
                qml.ControlledPhaseShift(ps[2], wires=q); qml.CRY(ps[0], wires=q); qml.ControlledPhaseShift(ps[1], wires=q)
            elif ins.name == "RZX": qml.Hadamard(q[1]); qml.IsingZZ(ps[0], wires=q); qml.Hadamard(q[1])
            elif ins.name == "MCX": qml.MultiControlledX(wires=q)
            else: qml.QubitUnitary(_matrix(ins), wires=q)
    return qfunc


def pauli_to_pennylane(observable):
    """PauliSum -> PennyLane operator with matching wire labels."""
    qml = _need("pennylane", "pennylane", "PennyLane")
    n = observable.n_qubits
    ops = [qml.pauli.string_to_pauli_word(label, wire_map={n - 1 - k: k for k in range(n)}) for label in observable.terms]
    return qml.dot([float(v) for v in observable.terms.values()], ops)


def to_pennylane_qnode(circuit, observable, *, device=None, diff_method: str = "best", shots: int | None = None):
    """QNode returning ``<observable>``; call it with parameter values in ``circuit.parameters`` order."""
    c = as_ir(circuit)
    qfunc = apply_to_pennylane(c)
    qml = _need("pennylane", "pennylane", "PennyLane")
    if observable.n_qubits != c.n_qubits:
        raise QuantumError("observable width differs from circuit")
    op = pauli_to_pennylane(observable)

    def body(*values):
        qfunc(*values)
        return qml.expval(op)
    node = qml.QNode(body, device or qml.device("default.qubit", wires=c.n_qubits), diff_method=diff_method)
    return node if shots is None else qml.set_shots(node, shots=shots)


__all__ = ["as_ir", "to_qiskit", "from_qiskit", "to_cirq", "to_braket", "apply_to_pennylane", "pauli_to_pennylane",
           "to_pennylane_qnode"]
