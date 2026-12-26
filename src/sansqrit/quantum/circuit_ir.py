"""Canonical typed Circuit IR (register V2-001, V2-002, V2-008, CMP-001..CMP-010, CMP-108, FP-07, G-38).

``CircuitIR`` is the versioned, serialisable description of a quantum program:
gates with float or symbolic parameters, measurements into classical bits,
resets, barriers, explicit unitaries and classically conditioned gates.
The 0.3.x :class:`sansqrit.circuit.Circuit` converts losslessly with
:meth:`CircuitIR.from_legacy` / :meth:`CircuitIR.to_legacy` (migration path G-38).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..errors import QuantumError, UnboundParameterError, ValidationError
from .parameters import Parameter, ParameterExpression, expression_from_dict, parse_expression

SQIR_SCHEMA = "sansqrit.circuit_ir/1"

# name -> (n_qubits or None for variadic, n_params)
INSTRUCTION_SET: dict[str, tuple[int | None, int]] = {
    **{g: (1, 0) for g in ("I", "X", "Y", "Z", "H", "S", "Sdg", "T", "Tdg", "SX", "SXdg")},
    **{g: (1, 1) for g in ("Rx", "Ry", "Rz", "Phase", "U1")}, "U2": (1, 2), "U3": (1, 3),
    **{g: (2, 0) for g in ("CNOT", "CZ", "CY", "CH", "CSX", "SWAP", "iSWAP", "SqrtSWAP", "fSWAP", "DCX", "ECR", "MS")},
    **{g: (2, 1) for g in ("CRx", "CRy", "CRz", "CP", "RXX", "RYY", "RZZ", "RZX")}, "CU": (2, 3),
    **{g: (3, 0) for g in ("Toffoli", "CCZ", "Fredkin")},
    "MCX": (None, 0), "MCZ": (None, 0),
}
DIRECTIVES = {"measure", "reset", "barrier", "unitary"}
_ALIASES = {"CX": "CNOT", "CCX": "Toffoli", "CSWAP": "Fredkin", "P": "Phase", "U": "U3", "C3X": "MCX", "C4X": "MCX",
            "RX": "Rx", "RY": "Ry", "RZ": "Rz", "SDG": "Sdg", "TDG": "Tdg", "SXDG": "SXdg", "ID": "I",
            "CRX": "CRx", "CRY": "CRy", "CRZ": "CRz", "ISWAP": "iSWAP"}
SELF_INVERSE = {"I", "X", "Y", "Z", "H", "CNOT", "CZ", "CY", "CH", "SWAP", "Toffoli", "CCZ", "Fredkin", "MCX", "MCZ"}
INVERSE_PAIR = {"S": "Sdg", "Sdg": "S", "T": "Tdg", "Tdg": "T", "SX": "SXdg", "SXdg": "SX"}
NEGATE_PARAM = {"Rx", "Ry", "Rz", "Phase", "U1", "CRx", "CRy", "CRz", "CP", "RXX", "RYY", "RZZ", "RZX"}


def canonical_name(name: str) -> str:
    if not isinstance(name,str):raise ValidationError("instruction name must be text",code="SQ-210")
    if name in INSTRUCTION_SET or name in DIRECTIVES:
        return name
    up = name.upper()
    if up in _ALIASES:
        return _ALIASES[up]
    if name in _ALIASES:
        return _ALIASES[name]
    for k in INSTRUCTION_SET:
        if k.lower() == name.lower():
            return k
    if name.lower() in DIRECTIVES:
        return name.lower()
    raise ValidationError(f"unknown instruction {name!r}", code="SQ-210",
                          remediation="Use a gate from sansqrit.quantum.INSTRUCTION_SET or add a 'unitary' instruction.")


ParamValue = float | ParameterExpression


@dataclass
class Instruction:
    name: str
    qubits: tuple[int, ...]
    params: tuple[ParamValue, ...] = ()
    clbits: tuple[int, ...] = ()
    condition: tuple[int, int] | None = None  # (clbit, value): apply only if c[clbit] == value
    matrix: np.ndarray | None = None
    label: str | None = None

    @property
    def is_gate(self) -> bool:
        return self.name not in {"measure", "reset", "barrier"}

    @property
    def parameters(self) -> set[Parameter]:
        out: set[Parameter] = set()
        for p in self.params:
            if isinstance(p, ParameterExpression):
                out |= p.parameters
        return out

    def numeric_params(self) -> tuple[float, ...]:
        vals = []
        for p in self.params:
            if isinstance(p, ParameterExpression):
                if p.parameters:
                    raise UnboundParameterError(f"instruction {self.name} on {self.qubits} has unbound parameters "
                                                f"{sorted(x.name for x in p.parameters)}")
                vals.append(p.evaluate({}))
            else:
                vals.append(float(p))
        return tuple(vals)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "qubits": list(self.qubits)}
        if self.params:
            d["params"] = [p.to_dict() if isinstance(p, ParameterExpression) else float(p) for p in self.params]
        if self.clbits:
            d["clbits"] = list(self.clbits)
        if self.condition is not None:
            d["condition"] = list(self.condition)
        if self.matrix is not None:
            m = np.asarray(self.matrix, dtype=complex)
            d["matrix"] = {"re": m.real.tolist(), "im": m.imag.tolist()}
        if self.label:
            d["label"] = self.label
        return d


@dataclass
class CircuitIR:
    """Typed circuit. Qubit 0 is the least significant bit of basis indices and bitstrings' rightmost char."""

    n_qubits: int
    n_clbits: int = 0
    instructions: list[Instruction] = field(default_factory=list)
    name: str = "circuit"
    metadata: dict[str, Any] = field(default_factory=dict)
    global_phase: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.n_qubits, int) or self.n_qubits <= 0:
            raise ValidationError(f"n_qubits must be a positive integer, got {self.n_qubits!r}")
        if type(self.n_clbits)!=int or self.n_clbits < 0:
            raise ValidationError("n_clbits must be a nonnegative integer")
        if not isinstance(self.global_phase,(int,float)) or not math.isfinite(self.global_phase):raise ValidationError("global phase must be finite")

    # ------------------------------------------------------------ append
    def append(self, name: str, qubits: Sequence[int], params: Sequence[Any] = (), *,
               clbits: Sequence[int] = (), condition: tuple[int, int] | None = None,
               matrix: Any = None, label: str | None = None) -> "CircuitIR":
        name = canonical_name(name)
        qubits = tuple(qubits)
        clbits = tuple(clbits)
        if any(not isinstance(q,(int,np.integer)) or isinstance(q,(bool,np.bool_)) for q in qubits+clbits):
            raise ValidationError("wire indices must be integers",code="SQ-211")
        qubits = tuple(int(q) for q in qubits)
        for q in qubits:
            if q < 0 or q >= self.n_qubits:
                raise ValidationError(f"{name}: qubit {q} out of range 0..{self.n_qubits - 1}", code="SQ-211")
        if len(set(qubits)) != len(qubits):
            raise ValidationError(f"{name}: repeated qubit in {qubits}", code="SQ-212")
        ps: list[ParamValue] = []
        for p in params:
            if isinstance(p, str):
                p = parse_expression(p, {x.name: x for x in self.parameters})
            if isinstance(p, ParameterExpression):
                ps.append(p)
            else:
                v = float(p)
                if not math.isfinite(v):
                    raise ValidationError(f"{name}: non-finite parameter {p!r}", code="SQ-213")
                ps.append(v)
        if not qubits or (name != "measure" and clbits) or (name != "unitary" and matrix is not None) or (name in DIRECTIVES and ps):
            raise ValidationError("invalid instruction fields",code="SQ-216")
        if name in INSTRUCTION_SET:
            nq, np_ = INSTRUCTION_SET[name]
            if nq is not None and len(qubits) != nq:
                raise ValidationError(f"{name} acts on {nq} qubit(s), got {len(qubits)}", code="SQ-214")
            if nq is None and len(qubits) < 2:
                raise ValidationError(f"{name} needs at least 2 qubits", code="SQ-214")
            if len(ps) != np_:
                raise ValidationError(f"{name} takes {np_} parameter(s), got {len(ps)}", code="SQ-215")
        elif name == "measure":
            if len(clbits) != len(qubits) or len(set(clbits)) != len(clbits):
                raise ValidationError("measure needs one clbit per qubit", code="SQ-216")
        elif name == "unitary":
            m = np.asarray(matrix, dtype=complex)
            if m.shape != (2 ** len(qubits), 2 ** len(qubits)):
                raise ValidationError(f"unitary matrix shape {m.shape} does not match {len(qubits)} qubit(s)")
            if not np.allclose(m.conj().T @ m, np.eye(m.shape[0]), atol=1e-8):
                raise ValidationError("unitary instruction matrix is not unitary", code="SQ-217")
            matrix = m
        for c in clbits:
            if c < 0 or c >= self.n_clbits:
                raise ValidationError(f"clbit {c} out of range (circuit has {self.n_clbits})", code="SQ-218")
        if condition is not None:
            if not isinstance(condition,(tuple,list)) or len(condition)!=2 or any(not isinstance(x,(int,np.integer)) for x in condition):raise ValidationError("invalid condition",code="SQ-219")
            cb, val = condition
            if cb < 0 or cb >= self.n_clbits or val not in (0, 1):
                raise ValidationError(f"invalid condition {condition}", code="SQ-219")
        self.instructions.append(Instruction(name, qubits, tuple(ps), tuple(int(c) for c in clbits),
                                             tuple(condition) if condition else None, matrix, label))
        return self

    # gate helpers (lower-case, Qiskit-like) ------------------------------
    def i(self, q): return self.append("I", [q])
    def x(self, q, **kw): return self.append("X", [q], **kw)
    def y(self, q, **kw): return self.append("Y", [q], **kw)
    def z(self, q, **kw): return self.append("Z", [q], **kw)
    def h(self, q, **kw): return self.append("H", [q], **kw)
    def s(self, q): return self.append("S", [q])
    def sdg(self, q): return self.append("Sdg", [q])
    def t(self, q): return self.append("T", [q])
    def tdg(self, q): return self.append("Tdg", [q])
    def sx(self, q): return self.append("SX", [q])
    def rx(self, theta, q): return self.append("Rx", [q], [theta])
    def ry(self, theta, q): return self.append("Ry", [q], [theta])
    def rz(self, theta, q): return self.append("Rz", [q], [theta])
    def p(self, theta, q): return self.append("Phase", [q], [theta])
    def u(self, theta, phi, lam, q): return self.append("U3", [q], [theta, phi, lam])
    def cx(self, c, t, **kw): return self.append("CNOT", [c, t], **kw)
    def cz(self, c, t): return self.append("CZ", [c, t])
    def cy(self, c, t): return self.append("CY", [c, t])
    def ch(self, c, t): return self.append("CH", [c, t])
    def swap(self, a, b): return self.append("SWAP", [a, b])
    def crx(self, theta, c, t): return self.append("CRx", [c, t], [theta])
    def cry(self, theta, c, t): return self.append("CRy", [c, t], [theta])
    def crz(self, theta, c, t): return self.append("CRz", [c, t], [theta])
    def cp(self, theta, c, t): return self.append("CP", [c, t], [theta])
    def rxx(self, theta, a, b): return self.append("RXX", [a, b], [theta])
    def ryy(self, theta, a, b): return self.append("RYY", [a, b], [theta])
    def rzz(self, theta, a, b): return self.append("RZZ", [a, b], [theta])
    def ccx(self, a, b, t): return self.append("Toffoli", [a, b, t])
    def ccz(self, a, b, c): return self.append("CCZ", [a, b, c])
    def cswap(self, c, a, b): return self.append("Fredkin", [c, a, b])
    def mcx(self, controls: Sequence[int], target: int): return self.append("MCX", [*controls, target])
    def mcz(self, qubits: Sequence[int]): return self.append("MCZ", list(qubits))
    def unitary(self, matrix, qubits: Sequence[int], label: str | None = None):
        """Apply an explicit unitary. The first listed qubit is the most significant bit of the matrix index
        (the same convention as the built-in two-qubit gates, e.g. CNOT's control). To re-apply a matrix from
        ``unitary_matrix()`` (little-endian, qubit 0 least significant) pass the qubits in reverse order:
        ``c.unitary(other.unitary_matrix(), list(reversed(range(n))))``."""
        return self.append("unitary", list(qubits), matrix=matrix, label=label)
    def barrier(self, *qubits: int): return self.append("barrier", list(qubits) or list(range(self.n_qubits)))
    def reset(self, q: int): return self.append("reset", [q])

    def measure(self, qubit: int | Sequence[int], clbit: int | Sequence[int]) -> "CircuitIR":
        qs = [qubit] if isinstance(qubit, int) else list(qubit)
        cs = [clbit] if isinstance(clbit, int) else list(clbit)
        return self.append("measure", qs, clbits=cs)

    def measure_all(self) -> "CircuitIR":
        if self.n_clbits < self.n_qubits:
            self.n_clbits = self.n_qubits
        return self.measure(list(range(self.n_qubits)), list(range(self.n_qubits)))

    # --------------------------------------------------------- structure
    def __len__(self) -> int:
        return len(self.instructions)

    def __iter__(self):
        return iter(self.instructions)

    @property
    def parameters(self) -> list[Parameter]:
        seen: dict[Parameter, None] = {}
        for ins in self.instructions:
            for p in sorted(ins.parameters, key=lambda x: (x.name, x.uid)):
                seen.setdefault(p, None)
        return sorted(seen, key=lambda x: (x.name, x.uid))

    @property
    def num_parameters(self) -> int:
        return len(self.parameters)

    def is_bound(self) -> bool:
        return not self.parameters

    def has_mid_circuit_measurement(self) -> bool:
        measured: set[int] = set()
        for ins in self.instructions:
            if ins.name == "measure":
                measured.update(ins.qubits)
            elif ins.name == "reset" or ins.condition is not None:
                return True
            elif ins.is_gate and measured.intersection(ins.qubits):
                return True
        return False

    def count_ops(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for ins in self.instructions:
            out[ins.name] = out.get(ins.name, 0) + 1
        return out

    def depth(self) -> int:
        level = [0] * self.n_qubits
        clevel = [0] * max(1, self.n_clbits)
        for ins in self.instructions:
            if ins.name == "barrier":
                m = max(level[q] for q in ins.qubits)
                for q in ins.qubits:
                    level[q] = m
                continue
            deps = [level[q] for q in ins.qubits] + [clevel[c] for c in ins.clbits]
            if ins.condition is not None:
                deps.append(clevel[ins.condition[0]])
            d = max(deps, default=0) + 1
            for q in ins.qubits:
                level[q] = d
            for c in ins.clbits:
                clevel[c] = d
        return max(level, default=0)

    def layers(self) -> list[list[int]]:
        """DAG layering: instruction indices grouped into dependency layers (CMP-003)."""
        level = [0] * self.n_qubits
        clevel = [0] * max(1, self.n_clbits)
        out: list[list[int]] = []
        for k, ins in enumerate(self.instructions):
            deps = [level[q] for q in ins.qubits] + [clevel[c] for c in ins.clbits]
            if ins.condition is not None:
                deps.append(clevel[ins.condition[0]])
            d = max(deps, default=0)
            while len(out) <= d:
                out.append([])
            out[d].append(k)
            for q in ins.qubits:
                level[q] = d + 1
            for c in ins.clbits:
                clevel[c] = d + 1
        return out

    def copy(self) -> "CircuitIR":
        c = CircuitIR(self.n_qubits, self.n_clbits, [], self.name, dict(self.metadata), self.global_phase)
        c.instructions = [Instruction(i.name, i.qubits, i.params, i.clbits, i.condition,
                                      None if i.matrix is None else np.array(i.matrix), i.label) for i in self.instructions]
        return c

    def compose(self, other: "CircuitIR", qubits: Sequence[int] | None = None) -> "CircuitIR":
        qubits = list(qubits) if qubits is not None else list(range(other.n_qubits))
        if len(qubits) != other.n_qubits or len(set(qubits))!=len(qubits) or any(type(q)!=int or not 0<=q<self.n_qubits for q in qubits):
            raise ValidationError("compose: invalid or non-injective qubit map")
        out = self.copy()
        out.n_clbits = max(out.n_clbits, other.n_clbits)
        for ins in other.instructions:
            out.append(ins.name,tuple(qubits[q] for q in ins.qubits),ins.params,clbits=ins.clbits,condition=ins.condition,matrix=ins.matrix,label=ins.label)
        out.global_phase += other.global_phase
        return out

    def inverse(self) -> "CircuitIR":
        out = CircuitIR(self.n_qubits, self.n_clbits, [], self.name + "_dg", dict(self.metadata), -self.global_phase)
        for ins in reversed(self.instructions):
            if not ins.is_gate:
                if ins.name == "barrier":
                    out.instructions.append(ins)
                    continue
                raise QuantumError(f"cannot invert a circuit containing {ins.name}")
            if ins.condition is not None:
                raise QuantumError("cannot invert a classically conditioned instruction")
            n, p = ins.name, ins.params
            if n == "unitary":
                out.instructions.append(Instruction(n, ins.qubits, (), (), None, np.asarray(ins.matrix).conj().T, ins.label))
                continue
            if n in SELF_INVERSE:
                new = Instruction(n, ins.qubits)
            elif n in INVERSE_PAIR:
                new = Instruction(INVERSE_PAIR[n], ins.qubits)
            elif n in NEGATE_PARAM:
                new = Instruction(n, ins.qubits, tuple(-x for x in p))
            elif n in {"U3", "CU"}:
                t, ph, la = p
                new = Instruction(n, ins.qubits, (-t, -la, -ph))
            elif n == "U2":
                ph, la = p
                new = Instruction("U3", ins.qubits, (-math.pi / 2, -la, -ph))
            else:
                from .matrices import gate_matrix
                m = gate_matrix(n, ins.numeric_params(), len(ins.qubits))
                new = Instruction("unitary", ins.qubits, (), (), None, m.conj().T, f"{n}_dg")
            out.instructions.append(new)
        return out

    # ----------------------------------------------------------- binding
    def bind(self, values: Mapping[Parameter | str, float] | Sequence[float], *, strict: bool = False) -> "CircuitIR":
        """Return a new circuit with parameters substituted. Partial binding is allowed (V2-019)."""
        params = self.parameters
        if not isinstance(values, Mapping):
            vals = list(values)
            if len(vals) != len(params):
                raise ValidationError(f"expected {len(params)} values in parameter order {[p.name for p in params]}, got {len(vals)}")
            mapping: dict[Parameter, float] = dict(zip(params, vals))
        else:
            by_name = {p.name: p for p in params}
            from collections import Counter
            ambiguous = {name for name,n in Counter(p.name for p in params).items() if n>1}
            mapping = {}
            for k, v in values.items():
                if isinstance(k, str):
                    if k in ambiguous:
                        raise ValidationError(f"ambiguous parameter name {k!r}; bind by Parameter identity")
                    if k not in by_name:
                        if strict:
                            raise ValidationError(f"circuit has no parameter named {k!r}")
                        continue
                    k = by_name[k]
                elif strict and k not in params:
                    raise ValidationError("parameter identity not in circuit")
                mapping[k] = float(v)
        if any(not math.isfinite(float(v)) for v in mapping.values()):
            raise ValidationError("parameter values must be finite")
        for param,value in mapping.items():
            if isinstance(param,Parameter) and param.bounds and not param.bounds[0]<=value<=param.bounds[1]:raise ValidationError(f"value outside parameter bounds: {param.name}")
        out = self.copy()
        for ins in out.instructions:
            if ins.params:
                ins.params = tuple(p.bind(mapping) if isinstance(p, ParameterExpression) else p for p in ins.params)
        return out

    assign_parameters = bind

    def sweep(self, grid: Mapping[Parameter | str, Sequence[float]]) -> list["CircuitIR"]:
        """Cartesian sweep over parameter values (V2-020)."""
        import itertools
        keys = list(grid)
        return [self.bind(dict(zip(keys, combo))) for combo in itertools.product(*(grid[k] for k in keys))]

    # --------------------------------------------------------- execution
    def statevector(self, values: Mapping | Sequence[float] | None = None) -> np.ndarray:
        from .simulator import StatevectorSimulator
        circ = self.bind(values) if values is not None else self
        return StatevectorSimulator().statevector(circ)

    def probabilities(self, values: Mapping | Sequence[float] | None = None) -> dict[str, float]:
        sv = self.statevector(values)
        p = np.abs(sv) ** 2
        return {format(i, f"0{self.n_qubits}b"): float(v) for i, v in enumerate(p) if v > 1e-15}

    def unitary_matrix(self, max_qubits: int = 12) -> np.ndarray:
        from .simulator import circuit_unitary
        return circuit_unitary(self, max_qubits=max_qubits)

    # ------------------------------------------------------ serialisation
    def to_dict(self) -> dict[str, Any]:
        return {"schema": SQIR_SCHEMA, "name": self.name, "n_qubits": self.n_qubits, "n_clbits": self.n_clbits,
                "global_phase": self.global_phase, "metadata": self.metadata,
                "instructions": [i.to_dict() for i in self.instructions]}

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), indent=kwargs.get("indent", 2), sort_keys=True)

    def save(self, path: str) -> str:
        from ..security import safe_path
        p = safe_path(path, write=True)
        p.write_text(self.to_json(), encoding="utf-8")
        return str(p)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CircuitIR":
        schema = d.get("schema", "")
        if not str(schema).startswith("sansqrit.circuit_ir/"):
            raise ValidationError(f"not a Sansqrit circuit IR document (schema={schema!r})")
        major = str(schema).split("/")[-1].split(".")[0]
        if major != SQIR_SCHEMA.split("/")[-1]:
            raise ValidationError(f"incompatible circuit IR major version {schema!r}; this release reads {SQIR_SCHEMA}")
        c = cls(int(d["n_qubits"]), int(d.get("n_clbits", 0)), [], d.get("name", "circuit"), dict(d.get("metadata", {})),
                float(d.get("global_phase", 0.0)))
        symbols: dict[tuple[str, int], Parameter] = {}
        for ins in d.get("instructions", []):
            params = [expression_from_dict(p, symbols) if isinstance(p, dict) else float(p) for p in ins.get("params", [])]
            matrix = None
            if "matrix" in ins:
                matrix = np.array(ins["matrix"]["re"]) + 1j * np.array(ins["matrix"]["im"])
            cond = ins.get("condition")
            c.append(ins["name"], ins["qubits"], params, clbits=ins.get("clbits", ()),
                     condition=tuple(cond) if cond else None, matrix=matrix, label=ins.get("label"))
        return c

    @classmethod
    def from_json(cls, text: str) -> "CircuitIR":
        return cls.from_dict(json.loads(text))

    @classmethod
    def load(cls, path: str) -> "CircuitIR":
        from ..security import safe_path
        return cls.from_json(safe_path(path).read_text(encoding="utf-8"))

    # ------------------------------------------------------------ legacy
    @classmethod
    def from_legacy(cls, circuit_or_ops: Any, n_qubits: int | None = None) -> "CircuitIR":
        """Convert a 0.3.x ``Circuit`` or list of ``GateOp`` (migration adapter, G-38)."""
        ops = getattr(circuit_or_ops, "operations", circuit_or_ops)
        n = n_qubits or getattr(circuit_or_ops, "n_qubits", None)
        if n is None:
            n = 1 + max((max(op.qubits) for op in ops if op.qubits), default=0)
        c = cls(int(n), name="legacy")
        for op in ops:
            c.append(op.name, op.qubits, op.params)
        return c

    def to_legacy(self):
        from ..circuit import Circuit
        out = Circuit(self.n_qubits)
        for ins in self.instructions:
            if ins.name == "barrier":
                continue
            if not ins.is_gate or ins.name == "unitary" or ins.condition is not None:
                raise QuantumError(f"legacy Circuit cannot hold {ins.name!r} (or conditioned gates); keep using CircuitIR")
            out.add(ins.name, *ins.qubits, params=ins.numeric_params())
        return out

    def to_qasm2(self) -> str:
        from .qasm_io import circuit_to_qasm2
        return circuit_to_qasm2(self)

    def to_qasm3(self) -> str:
        from .qasm_io import circuit_to_qasm3
        return circuit_to_qasm3(self)

    @classmethod
    def from_qasm(cls, text: str) -> "CircuitIR":
        from .qasm_io import parse_qasm
        return parse_qasm(text)

    def draw(self) -> str:
        """Plain-text listing (one instruction per line)."""
        lines = [f"{self.name}: {self.n_qubits} qubits, {self.n_clbits} clbits, depth {self.depth()}"]
        for k, ins in enumerate(self.instructions):
            ps = ", ".join(repr(p) if isinstance(p, ParameterExpression) else f"{p:.6g}" for p in ins.params)
            extra = f" -> c{list(ins.clbits)}" if ins.clbits else ""
            cond = f" if c[{ins.condition[0]}]=={ins.condition[1]}" if ins.condition else ""
            lines.append(f"{k:4d}  {ins.name}{'(' + ps + ')' if ps else ''} q{list(ins.qubits)}{extra}{cond}")
        return "\n".join(lines)

    def _repr_svg_(self) -> str | None:
        """Diagram for notebooks; larger circuits show their text form instead."""
        from ..compiler_a7 import circuit_svg
        from ..errors import ResourceLimitExceeded
        try:
            return circuit_svg(self)
        except ResourceLimitExceeded:
            return None

    def __repr__(self) -> str:
        return f"CircuitIR({self.name!r}, n_qubits={self.n_qubits}, n_clbits={self.n_clbits}, ops={len(self)}, params={self.num_parameters})"


def bell_circuit() -> CircuitIR:
    return CircuitIR(2, name="bell").h(0).cx(0, 1)


def ghz_circuit(n: int) -> CircuitIR:
    c = CircuitIR(n, name=f"ghz{n}").h(0)
    for q in range(n - 1):
        c.cx(q, q + 1)
    return c


def qft_circuit(n: int, *, swaps: bool = True, inverse: bool = False) -> CircuitIR:
    """Textbook QFT on n qubits (qubit n-1 is the most significant)."""
    c = CircuitIR(n, name="qft")
    for j in reversed(range(n)):
        c.h(j)
        for k in reversed(range(j)):
            c.cp(math.pi / 2 ** (j - k), k, j)
    if swaps:
        for q in range(n // 2):
            c.swap(q, n - 1 - q)
    return c.inverse() if inverse else c
