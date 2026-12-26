"""MLIR: circuits and programs as text in the ``qc`` dialect of MQT Core, and the way from there to QIR.

Writing needs no other package. ``check_mlir``, ``lower_mlir`` and ``run_mlir`` use the MLIR compiler inside MQT Core 4
(``pip install sansqrit[mlir]``). MQT QCEC still needs MQT Core 3, so the extras ``mlir`` and ``qcec`` belong in separate environments.
This is one dialect with one compiler behind it; it does not make Sansqrit programs portable to every MLIR tool.
"""
from __future__ import annotations

from typing import Any

from .controlflow_a23 import If, Program, While, _parameters, _unroll
from .errors import FeatureNotAvailableError, ResourceLimitExceeded, UnboundParameterError, ValidationError
from .qir_a29 import lower_gates

__all__ = ["check_mlir", "lower_mlir", "run_mlir", "to_mlir"]

_PLAIN = {"X": "x", "Y": "y", "Z": "z", "H": "h", "S": "s", "Sdg": "sdg", "T": "t", "Tdg": "tdg", "SX": "sx", "Rx": "rx", "Ry": "ry", "Rz": "rz", "Phase": "p", "SWAP": "swap"}
_CONTROLLED = {"CNOT": (1, "x"), "CZ": (1, "z"), "CY": (1, "y"), "Toffoli": (2, "x"), "CCZ": (2, "z")}


def _always_written(body, n_clbits: int) -> bool:
    """True when each bit is measured on every path before it is read or returned, so that no start value is needed."""
    def walk(nodes, written):
        for node in nodes:
            if isinstance(node, If):
                if not node.condition.uses() <= written:
                    return None
                both = [walk(node.then, set(written)), walk(node.otherwise, set(written))]
                if None in both:
                    return None
                written = both[0] & both[1]
            elif isinstance(node, While):
                return None
            else:
                for i in node:
                    if i.condition is not None and i.condition[0] not in written:
                        return None
                    if i.name == "measure" and i.condition is None:
                        written = written | set(i.clbits)
        return written
    return walk(body, set()) == set(range(n_clbits))


def to_mlir(source) -> str:
    """MLIR text of a circuit or ``Program``: gates, measurement, reset, ``if`` and bounded ``while``. The classical bits are returned."""
    from .interop import as_ir
    p = source if isinstance(source, Program) else Program.from_circuit(as_ir(source))
    body = _unroll(p.body)
    if _parameters(body):
        raise UnboundParameterError("give every parameter a value before exporting")
    if p.n_qubits > 10_000 or p.n_clbits > 10_000:
        raise ResourceLimitExceeded("MLIR export is limited to 10,000 qubits and bits")
    n = 0
    lines: list[str] = []

    def name() -> str:
        nonlocal n
        n += 1
        return f"%v{n}"

    def constant(value, kind, pad) -> str:
        v = name()
        lines.append(f"{pad}{v} = arith.constant {value} : {kind}")
        return v

    def number(x: float) -> str:
        t = repr(float(x))
        return t if "." in t else t.replace("e", ".0e")

    def read(b, pad) -> str:
        v = name()
        lines.append(f"{pad}{v} = cbit.load %c[%i{b}] : !cbit.reg<{p.n_clbits}>")
        return v

    def negate(v, pad) -> str:
        w = name()
        lines.append(f"{pad}{w} = arith.xori {v}, %true : i1")
        return w

    def test(cond, pad) -> str:
        if cond.op == "eq":
            parts = [read(b, pad) if cond.value >> k & 1 else negate(read(b, pad), pad) for k, b in enumerate(cond.bits)]
            word = "andi"
        elif cond.op == "not":
            return negate(test(cond.args[0], pad), pad)
        else:
            parts, word = [test(a, pad) for a in cond.args], {"and": "andi", "or": "ori"}[cond.op]
        out = parts[0]
        for x in parts[1:]:
            w = name()
            lines.append(f"{pad}{w} = arith.{word} {out}, {x} : i1")
            out = w
        return out

    def gates(c, pad):
        c = lower_gates(c, {*_PLAIN, *_CONTROLLED})
        for i in c:
            if i.name in {"I", "barrier"}:
                continue
            inner = pad
            if i.condition is not None:
                v = read(i.condition[0], pad)
                lines.append(f"{pad}scf.if {v if i.condition[1] else negate(v, pad)} {{")
                inner = pad + "  "
            if i.name == "measure":
                for q, b in zip(i.qubits, i.clbits):
                    v = name()
                    lines.append(f"{inner}{v} = qc.measure %q{q} : !qc.qubit -> i1")
                    lines.append(f"{inner}cbit.store {v}, %c[%i{b}] : !cbit.reg<{p.n_clbits}>")
            elif i.name == "reset":
                lines.extend(f"{inner}qc.reset %q{q} : !qc.qubit" for q in i.qubits)
            elif i.name in _PLAIN:
                angles = [constant(number(x), "f64", inner) for x in i.params]
                lines.append(f"{inner}qc.{_PLAIN[i.name]}{'(' + ', '.join(angles) + ')' if angles else ''} {', '.join(f'%q{q}' for q in i.qubits)} : {', '.join(['!qc.qubit'] * len(i.qubits))}")
            else:
                k, gate = _CONTROLLED[i.name]
                t = name()
                lines.extend([f"{inner}qc.ctrl({', '.join(f'%q{q}' for q in i.qubits[:k])}) targets ({t} = %q{i.qubits[k]}) {{", f"{inner}  qc.{gate} {t} : !qc.qubit", f"{inner}  qc.yield",
                              f"{inner}}} : {{{', '.join(['!qc.qubit'] * k)}}}, {{!qc.qubit}}"])
            if i.condition is not None:
                lines.append(f"{pad}}}")
        if c.global_phase and pad == "    ":  # inside a branch it cannot be observed
            lines.append(f"{pad}qc.gphase({constant(number(c.global_phase), 'f64', pad)})")

    def walk(nodes, pad):
        for node in nodes:
            if isinstance(node, If):
                v = test(node.condition, pad)
                lines.append(f"{pad}scf.if {v} {{")
                walk(node.then, pad + "  ")
                if node.otherwise:
                    lines.append(f"{pad}}} else {{")
                    walk(node.otherwise, pad + "  ")
                lines.append(f"{pad}}}")
            elif isinstance(node, While):
                raise FeatureNotAvailableError("loops that wait for a measurement are not exported to MLIR: their bound has no counterpart in the qc dialect; use to_qsharp or the block graph")
            else:
                gates(node, pad)
    pad = "    "
    size = max(p.n_clbits, 1)
    reg = f"!cbit.reg<{p.n_clbits}>"
    head = ["module {", f"  func.func @main(){' -> ' + reg if p.n_clbits else ''} attributes {{mqt.entry_point}} {{", f"{pad}%true = arith.constant true"]
    head += [f"{pad}%i{k} = arith.constant {k} : index" for k in range(max(p.n_qubits, size))]
    head.append(f'{pad}%q = memref.alloc() {{mqt.register_name = "q"}} : memref<{p.n_qubits}x!qc.qubit>')
    if p.n_clbits:
        start = "undefined" if _always_written(body, p.n_clbits) else "zero"
        head.append(f'{pad}%c = cbit.alloc(#cbit.init<{start}>) {{mqt.register_name = "c"}} : {reg}')
    head += [f"{pad}%q{k} = memref.load %q[%i{k}] : memref<{p.n_qubits}x!qc.qubit>" for k in range(p.n_qubits)]
    walk(body, pad)
    return "\n".join([*head, *lines, f"{pad}memref.dealloc %q : memref<{p.n_qubits}x!qc.qubit>", f"{pad}return{f' %c : {reg}' if p.n_clbits else ''}", "  }", "}", ""])


def _compiler():
    try:
        from mqt.core import mlir
    except ImportError as e:
        raise FeatureNotAvailableError("this needs the MLIR compiler of MQT Core 4 or newer: pip install sansqrit[mlir]") from e
    return mlir


def _program(text: str):
    m = _compiler()
    if not isinstance(text, str):
        raise ValidationError("MLIR must be given as text")
    try:
        p = m.QCProgram.from_mlir_str(text)
    except (RuntimeError, ValueError) as e:
        raise ValidationError(f"the MLIR verifier rejects this module: {str(e)[:400]}") from e
    if not p.is_valid:
        raise ValidationError("the MLIR module is not valid")
    return p


def check_mlir(text: str) -> dict[str, Any]:
    """Parse and verify MLIR text with MQT's compiler; returns its operation counts."""
    return {"valid": True, "operations": dict(_program(text).operation_counts())}


def lower_mlir(text: str, *, profile: str = "adaptive") -> str:
    """Lower MLIR text in the ``qc`` dialect to QIR text with MQT's compiler."""
    if profile not in {"base", "adaptive"}:
        raise ValidationError('profile is "base" or "adaptive"')
    m = _compiler()
    p = _program(text)
    try:
        return p.to_qir(getattr(m.QIRProfile, profile.upper())).to_llvm_ir()
    except (RuntimeError, ValueError) as e:
        raise FeatureNotAvailableError(f"the {profile} profile cannot hold this program: {str(e)[:400]}") from e


def run_mlir(text: str, *, shots: int = 1024, seed: int | None = None) -> dict[str, int]:
    """Sample MLIR text on MQT's decision-diagram simulator on this computer."""
    if type(shots) is not int or not 1 <= shots <= 10_000_000:
        raise ValidationError("shots must be between 1 and 10,000,000")
    return {str(k): int(v) for k, v in _compiler().sample(_program(text), shots, seed).items()}
