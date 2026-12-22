"""OpenQASM 2 import, OpenQASM 2/3 export and a QASM 3 subset importer (register CMP-016, CMP-017,
CMP-103, CMP-110, CMP-111, V2-009, FP-11).

Strict by default: unsupported statements (custom ``gate`` definitions, unknown
includes, loops, subroutines) raise ``ValidationError`` with the line number
instead of being dropped (no silent loss).
"""
from __future__ import annotations

import math
import re
from typing import Any

from ..errors import ValidationError
from .circuit_ir import CircuitIR, Instruction
from .parameters import Parameter, ParameterExpression, parse_expression

_TO_QASM = {"I": "id", "X": "x", "Y": "y", "Z": "z", "H": "h", "S": "s", "Sdg": "sdg", "T": "t", "Tdg": "tdg",
            "SX": "sx", "SXdg": "sxdg", "Rx": "rx", "Ry": "ry", "Rz": "rz", "Phase": "p", "U1": "u1", "U2": "u2",
            "U3": "u3", "CNOT": "cx", "CZ": "cz", "CY": "cy", "CH": "ch", "CSX": "csx", "SWAP": "swap",
            "CRx": "crx", "CRy": "cry", "CRz": "crz", "CP": "cp", "CU": "cu3", "RXX": "rxx", "RZZ": "rzz",
            "Toffoli": "ccx", "Fredkin": "cswap"}
# Only names defined by stdgates.inc; everything else is lowered exactly in _qasm3_gate.
_QASM3_NAMES = {k: v for k, v in dict(_TO_QASM, U1="p").items() if k not in {"SXdg", "CSX", "CU", "RXX", "RZZ"}}


def _qasm3_gate(name: str, params: tuple, q: tuple[int, ...]) -> list[str]:
    """Statements for one gate using stdgates.inc and gate modifiers (exact up to global phase)."""
    w = [f"q[{k}]" for k in q]
    ps = f"({', '.join(_fmt_param(p) for p in params)})" if params else ""
    if name in _QASM3_NAMES:
        return [f"{_QASM3_NAMES[name]}{ps} {', '.join(w)};"]
    if name == "SXdg":
        return [f"inv @ sx {w[0]};"]
    if name == "CSX":
        return [f"ctrl @ sx {w[0]}, {w[1]};"]
    if name in {"CCZ", "MCX", "MCZ", "C3X", "C4X"}:
        return [f"ctrl({len(q) - 1}) @ {'z' if name in {'CCZ', 'MCZ'} else 'x'} {', '.join(w)};"]
    if name in {"RXX", "RYY", "RZZ", "RZX", "MS"}:
        # Rotate each wire's Pauli to Z, apply exp(-i t/2 ZZ) = CX RZ CX, rotate back.
        axes = {"MS": "XX"}.get(name, name[1:])
        angle = ps or "(pi/2)"
        pre = [f"{'h' if a == 'X' else 'rx(pi/2)'} {x};" for a, x in zip(axes, w) if a != "Z"]
        post = [f"{'h' if a == 'X' else 'rx(-pi/2)'} {x};" for a, x in zip(axes, w) if a != "Z"]
        return [*pre, f"cx {w[0]}, {w[1]};", f"rz{angle} {w[1]};", f"cx {w[0]}, {w[1]};", *post]
    if name == "DCX":
        return [f"cx {w[0]}, {w[1]};", f"cx {w[1]}, {w[0]};"]
    raise ValidationError(f"gate {name} has no OpenQASM 3 form in strict mode", code="SQ-232")
_FROM_QASM = {v: k for k, v in _TO_QASM.items()}
_FROM_QASM.update({"cnot": "CNOT", "u": "U3", "cu1": "CP", "cphase": "CP", "phase": "Phase", "cu": "CU",
                   "ccz": "CCZ", "iswap": "iSWAP", "ryy": "RYY", "rzx": "RZX", "ecr": "ECR", "U": "U3", "CX": "CNOT",
                   "u0": "I"})
_STD_INCLUDES = {"qelib1.inc", "stdgates.inc"}


def _fmt_param(p: Any) -> str:
    if isinstance(p, ParameterExpression):
        return _expr_to_qasm(p)
    v = float(p)
    for k, name in ((1, "pi"), (2, "pi/2"), (4, "pi/4"), (-1, "-pi"), (-2, "-pi/2"), (-4, "-pi/4")):
        if abs(v - math.pi / k) < 1e-15:
            return name
    return repr(v)


def _expr_to_qasm(e: ParameterExpression) -> str:
    d = e.to_dict()

    def walk(n: dict) -> str:
        op = n["op"]
        if op == "const":
            return repr(n["value"])
        if op == "sym":
            return _qasm_ident(n["name"])
        if op in {"+", "-", "*", "/"}:
            return f"({walk(n['args'][0])} {op} {walk(n['args'][1])})"
        if op == "**":
            return f"({walk(n['args'][0])} ** {walk(n['args'][1])})"
        return f"{op}({walk(n['args'][0])})"
    return walk(d)


def _qasm_ident(name: str) -> str:
    return name.replace("[", "_").replace("]", "")


def circuit_to_qasm2(c: CircuitIR) -> str:
    if c.global_phase != 0: raise ValidationError("QASM cannot preserve global phase; use SQIR", code="SQ-231")
    if not c.is_bound():
        raise ValidationError("OpenQASM 2 cannot express free parameters; bind them or export QASM 3", code="SQ-230")
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{c.n_qubits}];"]
    if c.n_clbits:
        lines.append(f"creg c[{c.n_clbits}];")
    for ins in c.instructions:
        lines.append(_ins_to_qasm(ins, 2, c))
    return "\n".join(lines) + "\n"


def circuit_to_qasm3(c: CircuitIR) -> str:
    if c.global_phase != 0: raise ValidationError("QASM cannot preserve global phase; use SQIR", code="SQ-231")
    if any(i.name=="CU" for i in c): raise ValidationError("QASM3 CU phase-bearing gate unsupported", code="SQ-232")
    names=[_qasm_ident(p.name) for p in c.parameters]
    if len(names)!=len(set(names)) or any(not re.fullmatch(r"[A-Za-z_]\w*",n) or n in {"q","c","pi","e"} for n in names):
        raise ValidationError("QASM parameter names collide or are invalid", code="SQ-230")
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";']
    for p in c.parameters:
        lines.append(f"input float[64] {_qasm_ident(p.name)};")
    lines.append(f"qubit[{c.n_qubits}] q;")
    if c.n_clbits:
        lines.append(f"bit[{c.n_clbits}] c;")
    for ins in c.instructions:
        lines.append(_ins_to_qasm(ins, 3, c))
    return "\n".join(lines) + "\n"


def _ins_to_qasm(ins: Instruction, version: int, c: CircuitIR) -> str:
    if ins.condition is not None and not ins.is_gate:
        raise ValidationError("conditional directive export unsupported", code="SQ-233")
    qs = ", ".join(f"q[{q}]" for q in ins.qubits)
    if ins.name == "measure":
        if version == 2:
            return "\n".join(f"measure q[{q}] -> c[{b}];" for q, b in zip(ins.qubits, ins.clbits))
        return "\n".join(f"c[{b}] = measure q[{q}];" for q, b in zip(ins.qubits, ins.clbits))
    if ins.name == "reset":
        return f"reset {qs};"
    if ins.name == "barrier":
        return f"barrier {qs};"
    if ins.name == "unitary":
        raise ValidationError("explicit unitary matrices have no OpenQASM form; decompose first", code="SQ-231")
    if version == 3:
        stmts = _qasm3_gate(ins.name, ins.params, ins.qubits)
        if ins.condition is not None:
            cb, val = ins.condition
            # A bit compares with a bool in OpenQASM 3; reference parsers reject "== 1".
            stmts = [f"if (c[{cb}] == {'true' if val else 'false'}) {{ {st} }}" for st in stmts]
        return "\n".join(stmts)
    if ins.name in {"MCX", "MCZ"}:
        if len(ins.qubits) != 3:
            raise ValidationError(f"{ins.name} on {len(ins.qubits)} qubits has no QASM 2 form", code="SQ-232")
        if ins.name == "MCZ":
            raise ValidationError("ccz is not in qelib1.inc; export QASM 3 or decompose", code="SQ-232")
        name = "ccx"
    else:
        if ins.name not in _TO_QASM:
            raise ValidationError(f"gate {ins.name} has no OpenQASM 2 form in strict mode", code="SQ-232")
        name = _TO_QASM[ins.name]
    ps = f"({', '.join(_fmt_param(p) for p in ins.params)})" if ins.params else ""
    stmt = f"{name}{ps} {qs};"
    if ins.condition is not None:
        if c.n_clbits != 1:
            raise ValidationError("QASM 2 conditions compare the whole register; use QASM 3 for single-bit conditions",
                                  code="SQ-233")
        return f"if(c=={ins.condition[1]}) {stmt}"
    return stmt


_COMMENT = re.compile(r"//.*?$|/\*.*?\*/", re.S | re.M)


def parse_qasm(text: str) -> CircuitIR:
    """Parse OpenQASM 2.0 or the OpenQASM 3 subset that :func:`circuit_to_qasm3` writes."""
    src = _COMMENT.sub("", text)
    stmts = [s.strip() for s in _split_statements(src) if s.strip()]
    if not stmts or not re.fullmatch(r"OPENQASM\s+[23]\.[0-9]+\s*;", stmts[0], re.I):
        raise ValidationError("missing OPENQASM version header", code="SQ-240")
    version = stmts[0].split()[1].rstrip(";")
    major = version.split(".")[0]
    if major not in {"2", "3"}:
        raise ValidationError(f"unsupported OpenQASM version {version}", code="SQ-240")
    qregs: dict[str, tuple[int, int]] = {}
    cregs: dict[str, tuple[int, int]] = {}
    symbols: dict[str, Parameter] = {}
    nq = nc = 0
    body: list[tuple[int, str]] = []
    for lineno, st in enumerate(stmts[1:], start=2):
        m = re.fullmatch(r'include\s+"([^"]+)"', st.rstrip(';').strip())
        if m:
            if m.group(1) not in _STD_INCLUDES:
                raise ValidationError(f"statement {lineno}: include {m.group(1)!r} not allowed (only {sorted(_STD_INCLUDES)})",
                                      code="SQ-241")
            continue
        m = re.fullmatch(r"qreg\s+(\w+)\s*\[(\d+)\]\s*;", st) or re.fullmatch(r"qubit\s*\[(\d+)\]\s*(\w+)\s*;", st)
        if m:
            name, size = (m.group(1), int(m.group(2))) if st.startswith("qreg") else (m.group(2), int(m.group(1)))
            if body or size < 1 or name in qregs or name in cregs or name in symbols or (major == "2") != st.startswith("qreg"):
                raise ValidationError(f"statement {lineno}: invalid or duplicate quantum declaration", code="SQ-243")
            qregs[name] = (nq, size); nq += size
            continue
        m = re.fullmatch(r"creg\s+(\w+)\s*\[(\d+)\]\s*;", st) or re.fullmatch(r"bit\s*\[(\d+)\]\s*(\w+)\s*;", st)
        if m:
            name, size = (m.group(1), int(m.group(2))) if st.startswith("creg") else (m.group(2), int(m.group(1)))
            if body or size < 1 or name in qregs or name in cregs or name in symbols or (major == "2") != st.startswith("creg"):
                raise ValidationError(f"statement {lineno}: invalid or duplicate classical declaration", code="SQ-243")
            cregs[name] = (nc, size); nc += size
            continue
        m = re.fullmatch(r"input\s+(?:float|angle)(?:\[\d+\])?\s+(\w+)\s*;", st)
        if m:
            if body or major != "3" or m.group(1) in symbols or m.group(1) in qregs or m.group(1) in cregs:
                raise ValidationError(f"statement {lineno}: invalid or duplicate input declaration", code="SQ-243")
            symbols[m.group(1)] = Parameter(m.group(1))
            continue
        if st.startswith(("gate ", "def ", "for ", "while ", "opaque ")):
            raise ValidationError(f"statement {lineno}: '{st.split()[0]}' blocks are not supported by the strict importer",
                                  code="SQ-242")
        body.append((lineno, st))
    if nq == 0:
        raise ValidationError("no quantum register declared", code="SQ-243")
    c = CircuitIR(nq, nc, name="qasm_import")

    def qarg(tok: str) -> list[int]:
        tok = tok.strip()
        m = re.match(r"(\w+)\s*\[(\d+)\]$", tok)
        if m:
            reg, i = m.group(1), int(m.group(2))
            if reg not in qregs or i >= qregs[reg][1]:
                raise ValidationError(f"unknown qubit {tok}")
            return [qregs[reg][0] + i]
        if tok in qregs:
            off, size = qregs[tok]
            return list(range(off, off + size))
        raise ValidationError(f"unknown qubit argument {tok!r}")

    def carg(tok: str) -> list[int]:
        tok = tok.strip()
        m = re.match(r"(\w+)\s*\[(\d+)\]$", tok)
        if m:
            reg, i = m.group(1), int(m.group(2))
            if reg not in cregs or i >= cregs[reg][1]:
                raise ValidationError(f"unknown clbit {tok}")
            return [cregs[reg][0] + i]
        if tok in cregs:
            off, size = cregs[tok]
            return list(range(off, off + size))
        raise ValidationError(f"unknown classical argument {tok!r}")

    def handle(lineno: int, st: str, condition: tuple[int, int] | None = None) -> None:
        st = st.strip().rstrip(";").strip()
        m = re.match(r"if\s*\((\w+)(?:\[(\d+)\])?\s*==\s*(\d+|true|false)\)\s*\{?\s*(.*?)\s*\}?$", st)
        if m:
            reg, bit, val, inner = m.group(1), m.group(2), int({"true": "1", "false": "0"}.get(m.group(3), m.group(3))), m.group(4)
            if condition is not None or val not in (0, 1):
                raise ValidationError(f"statement {lineno}: nested or non-binary condition unsupported", code="SQ-244")
            if bit is None:
                if reg not in cregs or cregs[reg][1] != 1:
                    raise ValidationError(f"statement {lineno}: register-valued conditions are only supported on 1-bit registers")
                cb = cregs[reg][0]
            else:
                if major != "3" or reg not in cregs or int(bit) >= cregs[reg][1]:
                    raise ValidationError(f"statement {lineno}: invalid condition bit", code="SQ-244")
                cb = cregs[reg][0] + int(bit)
            handle(lineno, inner, (cb, val))
            return
        m = re.match(r"measure\s+(.+?)\s*->\s*(.+)$", st)
        if m:
            qs, cs = qarg(m.group(1)), carg(m.group(2))
            if condition is not None: raise ValidationError("conditional measurement unsupported", code="SQ-244")
            c.measure(qs, cs); return
        m = re.match(r"(.+?)\s*=\s*measure\s+(.+)$", st)
        if m:
            if condition is not None: raise ValidationError("conditional measurement unsupported", code="SQ-244")
            c.measure(qarg(m.group(2)), carg(m.group(1))); return
        if re.match(r"reset\s", st):
            if condition is not None: raise ValidationError("conditional reset unsupported", code="SQ-244")
            for q in qarg(st[5:]):
                c.reset(q)
            return
        if re.match(r"barrier\s", st):
            if condition is not None: raise ValidationError("conditional barrier unsupported", code="SQ-244")
            args = [q for tok in st[7:].split(",") if tok.strip() for q in qarg(tok)]
            c.barrier(*args); return
        m = re.match(r"ctrl\s*\((\d+)\)\s*@\s*([xz])\s+(.+)$", st)
        if m:
            qs = [q for tok in m.group(3).split(",") for q in qarg(tok)]
            if major != "3" or len(qs) != int(m.group(1))+1 or int(m.group(1))<1:
                raise ValidationError("control modifier arity mismatch", code="SQ-244")
            c.append("MCX" if m.group(2) == "x" else "MCZ", qs, condition=condition); return
        m = re.match(r"(inv|ctrl)\s*@\s*sx\s+(.+)$", st)
        if m:
            qs = [q for tok in m.group(2).split(",") for q in qarg(tok)]
            if major != "3" or len(qs) != (1 if m.group(1) == "inv" else 2):
                raise ValidationError("gate modifier arity mismatch", code="SQ-244")
            c.append("SXdg" if m.group(1) == "inv" else "CSX", qs, condition=condition); return
        m = re.match(r"([A-Za-z_]\w*)\s*(?:\((.*)\))?\s+(.+)$", st)
        if not m:
            raise ValidationError(f"statement {lineno}: cannot parse {st!r}", code="SQ-244")
        gname, pstr, qstr = m.group(1), m.group(2), m.group(3)
        if major == "3" and gname in {"cu","cu3"}:
            raise ValidationError("QASM3 CU phase-bearing gate unsupported", code="SQ-245")
        if gname not in _FROM_QASM:
            raise ValidationError(f"statement {lineno}: gate {gname!r} not supported", code="SQ-245")
        try:
            params = [parse_expression(p.strip(), symbols, allow_new_symbols=False) for p in _split_args(pstr)] if pstr else []
        except ValidationError as exc:
            raise ValidationError(f"statement {lineno}: {exc}", code=exc.code, remediation=exc.remediation) from None
        groups = [qarg(tok) for tok in _split_args(qstr)]
        width = max(len(g) for g in groups)
        if any(len(g) not in (1,width) for g in groups):
            raise ValidationError("incompatible register broadcast widths", code="SQ-244")
        for k in range(width):  # register broadcasting
            qs = [g[k] if len(g) > 1 else g[0] for g in groups]
            c.append(_FROM_QASM[gname], qs, params, condition=condition)

    for lineno, st in body:
        handle(lineno, st)
    return c


def _split_statements(src: str) -> list[str]:
    out, buf, depth = [], [], 0
    for ch in src:
        buf.append(ch)
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0: raise ValidationError("unbalanced QASM block", code="SQ-244")
            if depth == 0:
                out.append("".join(buf)); buf = []
        elif ch == ";" and depth == 0:
            out.append("".join(buf)); buf = []
    if depth or "".join(buf).strip():
        raise ValidationError("unterminated QASM statement or block", code="SQ-244")
    return out


def _split_args(s: str) -> list[str]:
    out, buf, depth = [], [], 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(buf)); buf = []
        else:
            buf.append(ch)
    if "".join(buf).strip():
        out.append("".join(buf))
    return out
