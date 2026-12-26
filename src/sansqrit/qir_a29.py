"""QIR, the LLVM form of quantum programs: write it, check it against its profile, read it back and run it exactly.

Writing, checking and reading need no other package. ``verify_qir`` and ``qir_bitcode`` use LLVM itself through ``pyqir``
(``pip install sansqrit[qir]``).

Two profiles are written. The base profile holds gates followed by measurements. The adaptive profile adds measurement in the
middle, reset, and forward branches on measured bits. Loops that depend on measurements, results computed with integers and
qubits allocated while running are not written and not read; they raise an error.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .controlflow_a23 import Block, Branch, Condition, FlowGraph, If, Jump, Program, Stop, While, _bind, _parameters, _unroll, bit, execute_graph, lower
from .errors import FeatureNotAvailableError, ResourceLimitExceeded, UnboundParameterError, ValidationError
from .quantum.circuit_ir import CircuitIR

__all__ = ["QirProgram", "check_qir", "from_qir", "lower_gates", "qir_bitcode", "to_qir", "verify_qir"]

_MAX_TEXT = 32 << 20

# Sansqrit gate -> QIR instruction; the angle, if any, comes first
_GATES = {"X": "x__body", "Y": "y__body", "Z": "z__body", "H": "h__body", "S": "s__body", "Sdg": "s__adj", "T": "t__body", "Tdg": "t__adj",
          "Rx": "rx__body", "Ry": "ry__body", "Rz": "rz__body", "CNOT": "cx__body", "CZ": "cz__body"}
_WIDER = {**_GATES, "SX": "sx__body", "CY": "cy__body", "SWAP": "swap__body", "RXX": "rxx__body", "RYY": "ryy__body", "RZZ": "rzz__body", "Toffoli": "ccx__body"}
_READ = {v: k for k, v in _WIDER.items()} | {"cnot__body": "CNOT", "ccnot__body": "Toffoli", "p__body": "Phase", "u3__body": "U3", "ccz__body": "CCZ", "sx__adj": "SXdg"}
_MEASURE = {"m__body", "mz__body", "mresetz__body"}
_READS = {"__quantum__rt__read_result", "__quantum__qis__read_result__body"}


def lower_gates(circuit, allowed) -> CircuitIR:
    """Rewrite every gate that is not in ``allowed`` with rotations and CNOT. Conditions, measurements and the global phase are kept."""
    from .interop import as_ir
    from .synthesis_a22 import translate_basis
    c, allowed = as_ir(circuit), set(allowed)
    if not {"Ry", "Rz", "CNOT"} <= allowed:
        raise ValidationError("the allowed gates must include Ry, Rz and CNOT")
    if not c.is_bound():
        raise UnboundParameterError("give every parameter a value before exporting")
    out = CircuitIR(c.n_qubits, c.n_clbits, name=c.name, metadata=dict(c.metadata), global_phase=c.global_phase)
    for i in c:
        if not i.is_gate or i.name in allowed:
            out.append(i.name, i.qubits, i.numeric_params(), clbits=i.clbits, condition=i.condition, matrix=i.matrix, label=i.label if i.is_gate else None)
            continue
        one = CircuitIR(len(i.qubits)).append(i.name, range(len(i.qubits)), i.numeric_params(), matrix=i.matrix)
        done, _ = translate_basis(one, ({"Ry", "Rz"}, "CNOT", ()))
        if i.condition is None:
            out.global_phase += done.global_phase  # with a condition the phase belongs to one classical outcome and cannot be observed
        for x in done:
            out.append(x.name, [i.qubits[q] for q in x.qubits], x.params, condition=i.condition)
    return out


def _as_program(source) -> Program:
    """The source as branches only: conditioned instructions become ``if`` nodes, ``for`` loops are written out."""
    if isinstance(source, Program):
        p = source
    else:
        from .interop import as_ir
        p = Program.from_circuit(as_ir(source))
    if _parameters(_unroll(p.body)):
        raise UnboundParameterError("give every parameter a value before exporting")

    def split(body):
        out = []
        for node in body:
            if isinstance(node, While):
                raise FeatureNotAvailableError("a loop that waits for a measurement needs backward branches, which neither QIR profile written here has")
            if isinstance(node, If):
                out.append(If(node.condition, split(node.then), split(node.otherwise)))
                continue
            part = CircuitIR(p.n_qubits, p.n_clbits)
            for i in lower_gates(node, _WIDER):
                if i.name == "barrier" or i.name == "I":
                    continue
                into = part
                if i.condition is not None:
                    last = out[-1] if out and not len(part) else None
                    same = isinstance(last, If) and last.condition == bit(*i.condition) and not last.otherwise and i.is_gate and len(last.then) == 1 \
                        and isinstance(last.then[0], CircuitIR) and all(x.is_gate for x in last.then[0])
                    if not same:
                        if len(part):
                            out.append(part)
                            part = CircuitIR(p.n_qubits, p.n_clbits)
                        out.append(If(bit(*i.condition), [CircuitIR(p.n_qubits, p.n_clbits)]))
                    into = out[-1].then[0]
                into.append(i.name, i.qubits, i.params, clbits=i.clbits)
            if len(part):
                out.append(part)
        return out
    q = Program(p.n_qubits, p.n_clbits, name=p.name)
    q.body[:] = split(_unroll(p.body))
    return q


def _number(x: float) -> str:
    """A decimal that LLVM reads back as exactly the same double."""
    t = repr(float(x))
    if "e" in t and "." not in t:
        t = t.replace("e", ".0e")
    return t


class _Writer:
    def __init__(self, typed: bool, dialect: str):
        self.typed, self.dialect = typed, dialect
        self.q, self.r, self.b = ("%Qubit*", "%Result*", "i8*") if typed else ("ptr", "ptr", "ptr")
        self.lines: list[str] = []
        self.declared: dict[str, str] = {}

    def pointer(self, kind: str, k: int) -> str:
        t = self.q if kind == "q" else self.r
        return f"{t} null" if k == 0 and not self.typed else f"{t} inttoptr (i64 {k} to {t})"

    def declare(self, name, result, args, note=""):
        self.declared.setdefault(name, f"declare {result} @{name}({', '.join(args)}){note}")

    def gate(self, i):
        name = _WIDER[i.name]
        if self.dialect == "pyqir":
            name = {"cx__body": "cnot__body", "ccx__body": "ccnot__body"}.get(name, name)
        name = "__quantum__qis__" + name
        self.declare(name, "void", ["double"] * len(i.params) + [self.q] * len(i.qubits))
        self.lines.append(f"  call void @{name}({', '.join([f'double {_number(p)}' for p in i.params] + [self.pointer('q', q) for q in i.qubits])})")

    def measure(self, q, r):
        name = "__quantum__qis__mz__body"
        self.declare(name, "void", [self.q, self.r + " writeonly"], " #1")
        self.lines.append(f"  call void @{name}({self.pointer('q', q)}, {self.pointer('r', r)})")

    def reset(self, q):
        name = "__quantum__qis__reset__body"
        self.declare(name, "void", [self.q], " #1")
        self.lines.append(f"  call void @{name}({self.pointer('q', q)})")


def to_qir(source, *, profile: str = "base", pointers: str = "opaque", dialect: str = "standard", entry: str = "main") -> str:
    """QIR text for a circuit, or for a ``Program`` with branches when ``profile="adaptive"``.

    Every classical bit that is measured is recorded with the label ``c[k]``; a bit that is never measured has no record. The
    global phase of the circuit cannot be observed and has no place in QIR, so it is left out. ``pointers="typed"`` writes the
    older QIR 1.0 pointer types, ``dialect="pyqir"`` the instruction name ``cnot`` instead of ``cx``.
    """
    if profile not in {"base", "adaptive"} or pointers not in {"opaque", "typed"} or dialect not in {"standard", "pyqir"}:
        raise ValidationError('profile is "base" or "adaptive", pointers "opaque" or "typed", dialect "standard" or "pyqir"')
    if not isinstance(entry, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", entry):
        raise ValidationError("the entry point needs a plain name")
    program = _as_program(source)
    graph = lower(program)
    if profile == "base":
        _refuse_beyond_base(graph)
    typed = pointers == "typed"
    w = _Writer(typed, dialect)
    order = _order(graph)
    known: dict[int, dict[int, Any]] = {order[0]: {}}
    results = 0
    w.declare("__quantum__rt__initialize", "void", [w.b])
    names = {k: f"block_{j}" for j, k in enumerate(order)}
    reads = 0
    outputs: list[tuple[int, int]] = []
    strings: list[str] = []
    for k in order:
        bits = dict(known[k])
        block = graph.blocks[k]
        w.lines.append(f"{names[k]}:")
        if k == order[0]:
            w.lines.append(f"  call void @__quantum__rt__initialize({w.b} null)")
        gates = [i for i in block.section if i.name != "measure"] if profile == "base" else list(block.section)
        final = [i for i in block.section if i.name == "measure"] if profile == "base" else []
        for i in gates + final:
            if i.name == "measure":
                for q, b in zip(i.qubits, i.clbits):
                    w.measure(q, results)
                    bits[b] = results
                    results += 1
            elif i.name == "reset":
                for q in i.qubits:
                    w.reset(q)
            else:
                w.gate(i)
        end = block.end
        if isinstance(end, Stop):
            for b, r in sorted(bits.items()):
                if r == "mixed":
                    raise FeatureNotAvailableError(f"classical bit {b} is written by different measurements depending on the branch; QIR results are fixed, so measure it after the branches")
                outputs.append((b, r))
            w.declare("__quantum__rt__array_record_output", "void", ["i64", w.b])
            w.lines.append(f"  call void @__quantum__rt__array_record_output(i64 {len(outputs)}, {w.b} null)")
            for j, (b, r) in enumerate(outputs):
                text = f"c[{b}]"
                size = len(text) + 1
                strings.append(f'@{j} = internal constant [{size} x i8] c"{text}\\00"')
                label = f"i8* getelementptr inbounds ([{size} x i8], [{size} x i8]* @{j}, i32 0, i32 0)" if typed else f"ptr @{j}"
                w.declare("__quantum__rt__result_record_output", "void", [w.r, w.b])
                w.lines.append(f"  call void @__quantum__rt__result_record_output({w.pointer('r', r)}, {label})")
            w.lines.append("  ret i64 0")
            continue
        targets = (end.to,) if isinstance(end, Jump) else (end.yes, end.no)
        if isinstance(end, Jump):
            w.lines.append(f"  br label %{names[end.to]}")
        else:
            for b in end.condition.uses():
                if bits.get(b) == "mixed":
                    raise FeatureNotAvailableError(f"a branch reads classical bit {b}, which different measurements write depending on an earlier branch")
            helper = 0

            def test(cond: Condition, yes: str, no: str):
                """Short-circuit jumps, so that only branches and no arithmetic on bits are needed."""
                nonlocal helper, reads
                if cond.op == "not":
                    test(cond.args[0], no, yes)
                elif cond.op in {"and", "or"}:
                    helper += 1
                    middle = f"{names[k]}_{helper}"
                    test(cond.args[0], *((middle, no) if cond.op == "and" else (yes, middle)))
                    w.lines.append(f"{middle}:")
                    test(cond.args[1], yes, no)
                else:
                    for j, b in enumerate(cond.bits):
                        want = cond.value >> j & 1
                        last = j == len(cond.bits) - 1
                        if not last:
                            helper += 1
                        good = yes if last else f"{names[k]}_{helper}"
                        if b not in bits:  # never measured, so it holds 0
                            w.lines.append(f"  br label %{good if want == 0 else no}")
                        else:
                            w.declare("__quantum__rt__read_result", "i1", [w.r + " readonly"])
                            w.lines.append(f"  %r{reads} = call i1 @__quantum__rt__read_result({w.pointer('r', bits[b])})")
                            w.lines.append(f"  br i1 %r{reads}, label %{good if want else no}, label %{no if want else good}")
                            reads += 1
                        if not last:
                            w.lines.append(f"{good}:")
            test(end.condition, names[end.yes], names[end.no])
        for t in targets:
            if t not in known:
                known[t] = dict(bits)
            else:
                old = known[t]
                known[t] = {b: old.get(b) if b in old and b in bits and old[b] == bits[b] else "mixed" for b in old.keys() | bits.keys()}
    head = [f"; written by Sansqrit, QIR {profile} profile", f'source_filename = "{entry}"', ""]
    if typed:
        head += ["%Qubit = type opaque", "%Result = type opaque", ""]
    major = 1 if typed else 2
    tail = ["", *w.declared.values(), "",
            f'attributes #0 = {{ "entry_point" "output_labeling_schema"="labeled" "qir_profiles"="{profile}_profile" "required_num_qubits"="{program.n_qubits}" "required_num_results"="{results}" }}',
            'attributes #1 = { "irreversible" }', "", "!llvm.module.flags = !{!0, !1, !2, !3}", f'!0 = !{{i32 1, !"qir_major_version", i32 {major}}}',
            '!1 = !{i32 7, !"qir_minor_version", i32 0}', '!2 = !{i32 1, !"dynamic_qubit_management", i1 false}', '!3 = !{i32 1, !"dynamic_result_management", i1 false}', ""]
    text = "\n".join([*head, *strings, "", f"define i64 @{entry}() #0 {{", *w.lines, "}", *tail])
    if len(text) > _MAX_TEXT:
        raise ResourceLimitExceeded("the QIR text would exceed 32 MiB")
    return text


def _refuse_beyond_base(graph: FlowGraph) -> None:
    if len(graph.blocks) != 1:
        raise FeatureNotAvailableError('the base profile has no branches; use profile="adaptive"')
    measured: set[int] = set()
    bits: set[int] = set()
    for i in graph.blocks[0].section:
        if i.name == "reset":
            raise FeatureNotAvailableError('the base profile has no reset; use profile="adaptive"')
        if measured & set(i.qubits) or bits & set(i.clbits):
            raise FeatureNotAvailableError('the base profile measures each qubit and each bit once, after all its gates; use profile="adaptive"')
        if i.name == "measure":
            measured |= set(i.qubits)
            bits |= set(i.clbits)


def _order(graph: FlowGraph) -> list[int]:
    """Blocks so that every branch goes forward."""
    if graph.loop_heads():
        raise FeatureNotAvailableError("backward branches are not supported")
    entries = [0] * len(graph.blocks)
    for k in range(len(graph.blocks)):
        for t in set(graph.successors(k)):
            entries[t] += 1
    ready, order = [0], []
    while ready:
        k = ready.pop()
        order.append(k)
        for t in sorted(set(graph.successors(k)), reverse=True):
            entries[t] -= 1
            if not entries[t]:
                ready.append(t)
    return order


# --------------------------------------------------------------------------- reading
@dataclass
class QirProgram:
    """A checked QIR program. Classical bit ``k`` of ``graph`` is QIR result ``k``; ``outputs`` lists (result, label) in recorded order."""

    graph: FlowGraph
    outputs: list[tuple[int, str]]
    profile: str
    entry: str
    report: dict[str, Any] = field(default_factory=dict)

    def probabilities(self, *, max_qubits: int = 6) -> dict[str, float]:
        """Exact probabilities of the recorded results; the first recorded result is on the right."""
        out: dict[str, float] = {}
        for key, p in execute_graph(self.graph, max_qubits=max_qubits).probabilities().items():
            bits = key[::-1]
            name = "".join(bits[r] for r, _ in reversed(self.outputs))
            out[name] = out.get(name, 0.0) + p
        return {k: v for k, v in sorted(out.items()) if v > 1e-15}

    def to_circuit(self) -> CircuitIR:
        """The program as one circuit when it has no branches."""
        if len(self.graph.blocks) != 1:
            raise FeatureNotAvailableError("a program with branches is not one circuit; use .graph")
        return self.graph.blocks[0].section.copy()


_CALL = re.compile(r"^(?:(%[\w.$-]+)\s*=\s*)?(?:tail\s+)?call\s+(?:zeroext\s+)?(void|i1)\s+@([\w.$]+)\s*\((.*)\)(?:\s*#\d+)?$")
_BR = re.compile(r"^br\s+i1\s+(%[\w.$-]+)\s*,\s*label\s+%([\w.$-]+)\s*,\s*label\s+%([\w.$-]+)$")
_LOGIC = re.compile(r"^(%[\w.$-]+)\s*=\s*(and|or|xor)\s+(?:disjoint\s+)?i1\s+(%[\w.$-]+|true|false)\s*,\s*(%[\w.$-]+|true|false)$")
_NUMBER = r"[-+]?\d+(?:\.\d*(?:[eE][-+]?\d+)?)?|f?0x[0-9A-Fa-f]{16}"  # LLVM 22 and newer write f0x


def _logic(op: str, a: str, b: str, values: dict[str, Condition]) -> Condition:
    """The condition that an LLVM operation on two measured bits stands for."""
    fixed = {"true": True, "false": False}
    if a in fixed:
        a, b = b, a
    if a in fixed or a not in values or (b not in fixed and b not in values):
        raise ValidationError(f"{op} uses a value that is not a measured bit")
    x = values[a]
    if b in fixed:
        if op == "xor":
            return ~x if fixed[b] else x
        if (op == "and") == fixed[b]:
            return x
        raise FeatureNotAvailableError("a condition that is always the same is not supported")
    y = values[b]
    return x & y if op == "and" else x | y if op == "or" else (x & ~y) | (~x & y)


def _strip(line: str) -> str:
    """Remove a comment, but not a semicolon inside a string."""
    quoted = False
    for k, ch in enumerate(line):
        if ch == '"':
            quoted = not quoted
        elif ch == ";" and not quoted:
            return line[:k].strip()
    return line.strip()


def _split_args(text: str) -> list[str]:
    out, depth, start = [], 0, 0
    for k, ch in enumerate(text):
        depth += (ch in "([") - (ch in ")]")
        if depth < 0:
            raise ValidationError("unbalanced brackets in a QIR call")
        if ch == "," and not depth:
            out.append(text[start:k].strip())
            start = k + 1
    if text[start:].strip():
        out.append(text[start:].strip())
    return out


def _address(arg: str, kind: str) -> int:
    t = {"q": r"(?:%Qubit\*|ptr)", "r": r"(?:%Result\*|ptr)"}[kind]
    m = re.fullmatch(rf"{t}\s+(?:readonly\s+|writeonly\s+|nonnull\s+)*(?:(null)|inttoptr\s*\(i64\s+(\d{{1,9}})\s+to\s+{t}\))", arg)
    if not m:
        raise ValidationError(f"expected a fixed {'qubit' if kind == 'q' else 'result'} address, found {arg[:80]!r}", code="SQ-QIR")
    return 0 if m[1] else int(m[2])


def _double(arg: str) -> float:
    m = re.fullmatch(rf"double\s+({_NUMBER})", arg)
    if not m:
        raise ValidationError(f"expected a fixed angle, found {arg[:80]!r}")
    if "0x" in m[1]:
        import struct
        x = struct.unpack(">d", bytes.fromhex(m[1][-16:]))[0]
    else:
        x = float(m[1])
    if x != x or x in (float("inf"), float("-inf")):
        raise ValidationError("a QIR angle is not finite")
    return x


def _parse(text: str) -> QirProgram:
    if not isinstance(text, str):
        raise ValidationError("QIR must be given as text")
    if len(text) > _MAX_TEXT:
        raise ResourceLimitExceeded("the QIR text exceeds 32 MiB")
    lines = [_strip(x) for x in text.splitlines()]
    attributes = {m[1]: dict((a, b if b is not None else "") for a, b in re.findall(r'"([^"]*)"(?:="([^"]*)")?', m[2])) for x in lines if (m := re.fullmatch(r"attributes\s+#(\d+)\s*=\s*\{(.*)\}", x))}
    flags = {m[1]: m[2] for x in lines if (m := re.fullmatch(r'!\d+\s*=\s*!\{i32\s+\d+,\s*!"(\w+)",\s*(?:i\d+\s+)?(.+)\}', x))}
    labels = {}
    for x in lines:
        if m := re.fullmatch(r'@([\w.$]+)\s*=\s*(?:[a-z_]+\s+)*constant\s+\[(\d+)\s+x\s+i8\]\s+c"(.*)"(?:,\s*align\s+\d+)?', x):
            raw = re.sub(r"\\([0-9A-Fa-f]{2})", lambda h: chr(int(h[1], 16)), m[3])
            if len(raw) != int(m[2]) or not raw.endswith("\0"):
                raise ValidationError(f"string @{m[1]} has a wrong length")
            labels[m[1]] = raw[:-1]
    declared = {}
    functions = []
    k = 0
    while k < len(lines):
        x = lines[k]
        if x.startswith("declare "):
            m = re.fullmatch(r"declare\s+(?:zeroext\s+)?(void|i1|i64)\s+@([\w.$]+)\s*\((.*)\)(?:\s*local_unnamed_addr)?(?:\s*#(\d+))?", x)
            if not m:
                raise ValidationError(f"unreadable declaration: {x[:100]}")
            declared[m[2]] = attributes.get(m[4], {})
        elif x.startswith("define "):
            m = re.fullmatch(r"define\s+(?:dso_local\s+)?(void|i64)\s+@([\w.$]+)\s*\(\s*\)(?:\s*local_unnamed_addr)?(?:\s*#(\d+))?\s*\{", x)
            if not m:
                raise ValidationError(f"only entry points without arguments are supported: {x[:100]}")
            body = []
            k += 1
            while k < len(lines) and lines[k] != "}":
                if lines[k]:
                    body.append(lines[k])
                k += 1
            if k == len(lines):
                raise ValidationError("the entry point has no end")
            functions.append((m[2], attributes.get(m[3], {}), body))
        elif x and not re.match(r"(source_filename|target |attributes |@|!|%(Qubit|Result)\s*=\s*type opaque)", x):
            raise ValidationError(f"unexpected line outside a function: {x[:100]}")
        k += 1
    if len(functions) != 1 or "entry_point" not in functions[0][1]:
        raise ValidationError("QIR needs exactly one function, marked as the entry point")
    entry, marks, body = functions[0]
    profile = {"base_profile": "base", "adaptive_profile": "adaptive"}.get(marks.get("qir_profiles", ""))
    if profile is None:
        raise ValidationError(f"unknown QIR profile {marks.get('qir_profiles')!r}")
    try:
        n_qubits, n_results = int(marks["required_num_qubits"]), int(marks["required_num_results"])
    except (KeyError, ValueError):
        raise ValidationError("required_num_qubits and required_num_results must be given") from None
    if not 1 <= n_qubits <= 100_000 or not 0 <= n_results <= 1_000_000:
        raise ValidationError("the number of qubits or results is out of range")
    if flags.get("qir_major_version") not in {"1", "2"} or flags.get("dynamic_qubit_management") != "false" or flags.get("dynamic_result_management") != "false":
        raise ValidationError("the module flags must give QIR version 1 or 2 and fixed qubits and results")
    # split into basic blocks
    raw: dict[str, list[str]] = {}
    name = None
    for x in body:
        if m := re.fullmatch(r"([\w.$-]+):", x):
            name = m[1]
            if name in raw:
                raise ValidationError(f"block {name} appears twice")
            raw[name] = []
        else:
            if name is None:
                name = "entry"
                raw[name] = []
            raw[name].append(x)
    place = {n: j for j, n in enumerate(raw)}

    def to(n):
        if n not in place:
            raise ValidationError(f"branch to the unknown block {n}")
        return place[n]
    blocks, reads, values, outputs = [], [], {}, []
    recorded_in = set()
    for j, (n, rows) in enumerate(raw.items()):
        c = CircuitIR(n_qubits, n_results)
        end: Any = None
        for x in rows:
            if end is not None:
                raise ValidationError(f"block {n} continues after its end")
            if m := _CALL.fullmatch(x):
                target, result, fn, args = m[1], m[2], m[3], _split_args(m[4])
                if fn not in declared:
                    raise ValidationError(f"{fn} is called but not declared")
                if (target is not None or result == "i1") != (fn in _READS):
                    raise ValidationError(f"{fn} is used with the wrong return type")
                short = fn.removeprefix("__quantum__qis__")
                if recorded_in and not fn.endswith("_record_output"):
                    raise ValidationError("an instruction follows the recorded output")
                if fn in _READS:
                    if len(args) != 1 or target in values:
                        raise ValidationError("a result is read with one address into a new name")
                    r = _address(args[0], "r")
                    if r >= n_results:
                        raise ValidationError(f"result {r} is not among the {n_results} declared")
                    reads.append((r, j, len(c)))
                    values[target] = bit(r)
                elif fn == "__quantum__rt__initialize":
                    if j or len(c):
                        raise ValidationError("initialize must come first")
                elif fn in {"__quantum__rt__array_record_output", "__quantum__rt__tuple_record_output"}:
                    recorded_in.add(j)
                elif fn == "__quantum__rt__result_record_output":
                    if len(args) != 2:
                        raise ValidationError("a recorded result needs an address and a label")
                    r = _address(args[0], "r")
                    lab = re.search(r"@([\w.$]+)", args[1])
                    if lab and lab[1] not in labels:
                        raise ValidationError(f"unknown label @{lab[1]}")
                    if r >= n_results:
                        raise ValidationError(f"result {r} is not among the {n_results} declared")
                    outputs.append((r, labels[lab[1]] if lab else ""))
                    recorded_in.add(j)
                elif not fn.startswith("__quantum__qis__"):
                    raise FeatureNotAvailableError(f"runtime function {fn} is not supported")
                elif short in _MEASURE or short == "reset__body":
                    if "irreversible" not in declared[fn]:
                        raise ValidationError(f"{fn} must be marked irreversible")
                    if len(args) != (1 if short == "reset__body" else 2):
                        raise ValidationError(f"{fn} has the wrong number of arguments")
                    q = _address(args[0], "q")
                    if short == "reset__body":
                        c.append("reset", [q])
                    else:
                        c.append("measure", [q], clbits=[_address(args[1], "r")])
                        if short.startswith("mreset"):
                            c.append("reset", [q])
                elif short == "gphase__body" and len(args) == 1:
                    c.global_phase += _double(args[0])
                elif short in _READ:
                    if "irreversible" in declared[fn]:
                        raise ValidationError(f"the gate {fn} is marked irreversible")
                    angles = [a for a in args if a.startswith("double")]
                    if args[:len(angles)] != angles:
                        raise ValidationError(f"{fn}: the angle comes first")
                    c.append(_READ[short], [_address(a, "q") for a in args[len(angles):]], [_double(a) for a in angles])
                else:
                    raise FeatureNotAvailableError(f"instruction {fn} is not supported")
            elif m := _BR.fullmatch(x):
                if m[1] not in values:
                    raise ValidationError(f"the branch condition {m[1]} is not a result read before")
                end = ("read", m[1], to(m[2]), to(m[3]))
            elif m := _LOGIC.fullmatch(x):
                if m[1] in values:
                    raise ValidationError(f"{m[1]} is set twice")
                values[m[1]] = _logic(m[2], m[3], m[4], values)
            elif m := re.fullmatch(r"br\s+label\s+%([\w.$-]+)", x):
                end = Jump(to(m[1]))
            elif re.fullmatch(r"ret\s+(void|i64\s+0)", x):
                end = Stop()
            elif x.startswith("ret "):
                raise ValidationError("the entry point must return 0")
            else:
                raise FeatureNotAvailableError(f"LLVM instruction not supported in these profiles: {x[:100]}")
        if end is None:
            raise ValidationError(f"block {n} has no end")
        if isinstance(end, tuple):
            _, var, yes, no = end
            end = Jump(yes) if yes == no else Branch(values[var], yes, no)
        blocks.append(Block(c, end))
    graph = FlowGraph(n_qubits, n_results, blocks).check()
    _check_flow(graph, reads, outputs, recorded_in, profile)
    return QirProgram(graph, outputs, profile, entry, {"qubits": n_qubits, "results": n_results, "blocks": len(blocks), "instructions": sum(len(b.section) for b in blocks),
                                                       "version": f"{flags['qir_major_version']}.{flags.get('qir_minor_version', '0')}"})


def _check_flow(graph, reads, outputs, recorded_in, profile) -> None:
    """Rules about order: results are written once before they are read, and nothing goes backward."""
    try:
        order = _order(graph)
    except FeatureNotAvailableError:
        raise ValidationError("backward branches are not allowed in these profiles") from None
    stops = [k for k in order if isinstance(graph.blocks[k].end, Stop)]
    if len(stops) != 1 or recorded_in - set(stops):
        raise ValidationError("the output must be recorded in the single last block")
    if len({r for r, _ in outputs}) != len(outputs):
        raise ValidationError("a result is recorded twice")
    surely: dict[int, set[int]] = {0: set()}
    maybe: dict[int, set[int]] = {0: set()}
    for k in order:
        sure, may = set(surely[k]), set(maybe[k])
        here = [(at, r) for r, j, at in reads if j == k]
        for at, i in enumerate([*graph.blocks[k].section, None]):
            for a, r in here:
                if a == at and r not in sure:
                    raise ValidationError(f"result {r} may be read before it is measured")
            if i is not None and i.name == "measure":
                if i.clbits[0] in may:
                    raise ValidationError(f"result {i.clbits[0]} may be measured twice")
                sure.add(i.clbits[0])
                may.add(i.clbits[0])
        end = graph.blocks[k].end
        if isinstance(end, Branch) and not end.condition.uses() <= sure:
            raise ValidationError("a branch depends on a result that may not be measured")
        for t in graph.successors(k):
            surely[t] = surely[t] & sure if t in surely else set(sure)
            maybe[t] = maybe.get(t, set()) | may
        if k == stops[0] and not {r for r, _ in outputs} <= sure:
            raise ValidationError("a recorded result may never be measured")
    if profile == "base":
        if reads or any(isinstance(b.end, Branch) for b in graph.blocks):
            raise ValidationError("the base profile has no branches")
        done: set[int] = set()
        for k in order:
            for i in graph.blocks[k].section:
                if i.name == "reset" or done & set(i.qubits):
                    raise ValidationError("the base profile uses no qubit after its measurement and has no reset")
                if i.name == "measure":
                    done |= set(i.qubits)


def from_qir(text: str) -> QirProgram:
    """Read base or adaptive QIR text, also text written by other tools, after checking the rules of its profile."""
    q = _parse(text)
    from .controlflow_a23 import _tidy
    q.graph = _tidy(q.graph)
    return q


def check_qir(text: str, profile: str | None = None) -> dict[str, Any]:
    """Check QIR text against its profile and return its sizes. Wrong text raises an error that says what is wrong."""
    q = _parse(text)
    if profile is not None and q.profile != profile and not (profile == "adaptive" and q.profile == "base"):
        raise ValidationError(f"this is {q.profile} profile QIR, not {profile}")
    return {"profile": q.profile, "entry": q.entry, "outputs": [label for _, label in q.outputs], **q.report}


def _pyqir():
    try:
        import pyqir
    except ImportError as e:
        raise FeatureNotAvailableError("this needs LLVM through pyqir: pip install sansqrit[qir]") from e
    return pyqir


def _module(data):
    pyqir = _pyqir()
    try:
        m = pyqir.Module.from_bitcode(pyqir.Context(), bytes(data)) if isinstance(data, (bytes, bytearray)) else pyqir.Module.from_ir(pyqir.Context(), data)
    except Exception as e:
        raise ValidationError(f"LLVM cannot read this QIR: {str(e)[:300]}") from e
    problem = m.verify()
    if problem:
        raise ValidationError(f"LLVM rejects this QIR: {str(problem)[:300]}")
    return m


def verify_qir(data: str | bytes) -> str:
    """Let LLVM parse and verify QIR text or bitcode, and return LLVM's own printout of it."""
    return str(_module(data))


def qir_bitcode(source, **options) -> bytes:
    """LLVM bitcode (``.bc``) of a circuit, a program or QIR text."""
    return bytes(_module(source if isinstance(source, str) else to_qir(source, **options)).bitcode)
