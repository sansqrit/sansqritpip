"""Which compilers keep the meaning of which circuits: every result of every compiler, one row each.

    rows = correctness_board(board_compilers(), board_circuits())
    print(board_table(rows))

A compiler is a function from circuit to circuit, in Sansqrit's own form or in the form of the SDK it belongs to. Its output is
compared with the input by an exact calculation that shares no code with the compilers. Nothing is left out: a wrong result, a
refusal and a circuit that was too large to check stay in the table. "Correct" means that no entry of the matrix differs by more than
1e-7, "approximate" that the largest difference is below 1e-4. There is no total score and no average speed on purpose.
"""
from __future__ import annotations

import math
import statistics
import time
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from .errors import SansqritError, ValidationError
from .quantum.circuit_ir import CircuitIR, INSTRUCTION_SET

Compiler = Callable[[CircuitIR], CircuitIR]
STATUSES = ("correct", "approximate", "wrong", "refused", "failed", "not checked")


def board_circuits() -> dict[str, CircuitIR]:
    """The fixed set: textbook circuits and cases that compilers are known to get wrong."""
    out: dict[str, CircuitIR] = {}
    ghz = CircuitIR(6).h(0)
    for q in range(5):
        ghz.cx(q, q + 1)
    out["GHZ, 6 qubits"] = ghz
    qft = CircuitIR(5)
    for a in range(4, -1, -1):
        qft.h(a)
        for b in range(a - 1, -1, -1):
            qft.append("CP", [b, a], [math.pi / 2 ** (a - b)])
    out["Fourier transform, 5 qubits"] = qft.append("SWAP", [0, 4]).append("SWAP", [1, 3])
    adder = CircuitIR(6)
    for a, b, c in ((0, 1, 2), (2, 3, 4)):
        adder.append("Toffoli", [a, b, c]).cx(a, b)
    out["carry chain, 6 qubits"] = adder.append("Toffoli", [0, 2, 5])
    for name, seed, pool in (("random Clifford and T, 5 qubits", 1, ("H", "S", "T", "Tdg", "CNOT", "CZ", "X")), ("random rotations, 5 qubits", 2, ("Rx", "Ry", "Rz", "CNOT", "CZ", "RZZ")),
                             ("random gates of many kinds, 5 qubits", 3, ("SX", "ECR", "iSWAP", "CH", "CRy", "RXX", "Toffoli", "Fredkin", "SWAP", "U3"))):
        rng = np.random.default_rng(seed)
        c = CircuitIR(5)
        for _ in range(40):
            g = pool[rng.integers(len(pool))]
            n, p = INSTRUCTION_SET[g]
            c.append(g, rng.permutation(5)[:n].tolist(), rng.uniform(-math.pi, math.pi, p).tolist())
        out[name] = c
    small = CircuitIR(3)
    for k in range(3):
        small.append("Rx", [k], [10.0 ** -(5 + k)]).cx(k, (k + 1) % 3).append("Rz", [k], [3e-6])
    out["very small angles"] = small
    out["angles beyond a full turn"] = CircuitIR(2).h(0).append("Rz", [0], [7 * math.pi / 2]).append("CRz", [0, 1], [2 * math.pi]).h(0).append("CRx", [0, 1], [3 * math.pi])
    out["does nothing"] = CircuitIR(3).h(0).cx(0, 1).append("T", [1]).append("Tdg", [1]).cx(0, 1).h(0)
    out["leaves a swap"] = CircuitIR(3).cx(0, 1).cx(1, 0).cx(0, 1).h(2).cx(2, 0)
    teleport = CircuitIR(3, 2).append("Ry", [0], [0.8]).h(1).cx(1, 2).cx(0, 1).h(0)
    teleport.measure(0, 0)
    teleport.measure(1, 1)
    teleport.append("X", [2], condition=(1, 1))
    out["teleportation with corrections"] = teleport.append("Z", [2], condition=(0, 1))
    again = CircuitIR(2, 2).h(0)
    again.measure(0, 0)
    again.reset(0)
    again.h(0).cx(0, 1)
    again.measure(1, 1)
    out["measure, reset and use again"] = again
    return out


def _sdk_qiskit(level: int) -> Compiler:
    def run(c: CircuitIR) -> CircuitIR:
        from qiskit import transpile

        from .interop import from_qiskit, to_qiskit
        steps = ["if_else", "measure", "reset"] if any(not i.is_gate or i.condition for i in c) else []
        t = from_qiskit(transpile(to_qiskit(c), basis_gates=["rz", "sx", "x", "cx", *steps], optimization_level=level, seed_transpiler=7))
        out, at = t, t.metadata.get("qiskit_final_index_layout")
        if at:  # Qiskit drops final swaps and states the new order instead; carry it out, so that the results can be compared
            holds = list(range(c.n_qubits))
            for q in range(c.n_qubits):
                k = holds.index(at[q])  # the qubit whose content belongs to q
                if k != q:
                    out.append("SWAP", [q, k])
                    holds[q], holds[k] = holds[k], holds[q]
        return out
    return run


def _sdk_pytket(c: CircuitIR) -> CircuitIR:
    from pytket.passes import DecomposeBoxes, FullPeepholeOptimise

    from .bridges_a29 import from_pytket, to_pytket
    t = to_pytket(c)
    DecomposeBoxes().apply(t)
    FullPeepholeOptimise(allow_swaps=False).apply(t)
    return from_pytket(t)


def _sdk_pyzx(c: CircuitIR) -> CircuitIR:
    from .bridges_a29 import zx_simplify
    return zx_simplify(c).circuit


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def board_compilers() -> dict[str, Compiler]:
    """The compilers of this package, and those of the SDKs that are installed."""
    from .compiler import compile_circuit
    from .rewrite_a30 import rewrite
    from .stack_a24 import compile_stack
    out: dict[str, Compiler] = {"Sansqrit rewrite": lambda c: rewrite(c)[0], "Sansqrit stack": lambda c: compile_stack(c).circuit, "Sansqrit compile_circuit": lambda c: compile_circuit(c).circuit}
    qiskit, pytket, pyzx = _version("qiskit"), _version("pytket"), _version("pyzx")
    if qiskit and int(qiskit.split(".")[0]) >= 1:  # older versions drop final swaps without saying so
        out.update({f"Qiskit {qiskit}, level {k}": _sdk_qiskit(k) for k in range(4)})
    if pytket:
        out[f"pytket {pytket}, FullPeepholeOptimise"] = _sdk_pytket
    if pyzx:
        out[f"PyZX {pyzx}, full reduction"] = _sdk_pyzx
    return out


def _state(c: CircuitIR, v: np.ndarray) -> dict[tuple[int, ...], np.ndarray]:
    """Unnormalised columns for every outcome of the classical bits, by direct multiplication. Resets sum over what they forget."""
    from .quantum.simulator import instruction_matrix
    n = c.n_qubits
    branches: list[tuple[tuple[int, ...], np.ndarray]] = [((0,) * c.n_clbits, v)]
    index = np.arange(1 << n)

    def gate(m: np.ndarray, qubits, x: np.ndarray) -> np.ndarray:
        row, rest = np.zeros(1 << n, np.int64), index.copy()
        for k, q in enumerate(qubits):
            row |= ((index >> q) & 1) << k
            rest &= ~(1 << q)
        out = np.zeros_like(x)
        for col in range(len(m)):
            place = rest | sum(((col >> k) & 1) << q for k, q in enumerate(qubits))
            out += m[row, col][:, None] * x[place]
        return out
    for i in c:
        if i.name == "barrier":
            continue
        new: list[tuple[tuple[int, ...], np.ndarray]] = []
        for bits, x in branches:
            if i.condition is not None and bits[i.condition[0]] != int(i.condition[1]):
                new.append((bits, x))
            elif i.is_gate:
                new.append((bits, gate(np.asarray(instruction_matrix(i)), i.qubits[::-1], x)))  # the first qubit is the highest bit of a gate matrix
            else:
                parts = [(bits, x)]
                for k, q in enumerate(i.qubits):
                    split = []
                    for b, y in parts:
                        for value in (0, 1):
                            z = np.where((((index >> q) & 1) == value)[:, None], y, 0)
                            if i.name == "reset":
                                split.append((b, z if value == 0 else z[index ^ (1 << q)]))
                            else:
                                split.append((b[:i.clbits[k]] + (value,) + b[i.clbits[k] + 1:], z))
                    parts = split
                new += parts
        branches = [(b, x) for b, x in new if np.abs(x).max() > 1e-14]
        if len(branches) > 1024:
            raise ResourceWarning
    out: dict[tuple[int, ...], np.ndarray] = {}
    for b, x in branches:  # the density matrix over inputs and outputs forgets global phases and unknown branches, and nothing else
        k = x.reshape(-1, order="F")
        out[b] = out.get(b, 0) + np.outer(k, k.conj())
    return out


def same_effect(a: CircuitIR, b: CircuitIR, *, max_qubits: int = 5, tolerance: float = 1e-7) -> tuple[bool | None, float]:
    """Do two circuits act the same on every input, for every outcome? Returns the answer, or None if too large, and the largest difference.

    Circuits of gates are compared column by column up to 10 qubits, others up to ``max_qubits``. Global phase is ignored.
    """
    n, plain = a.n_qubits, all(i.is_gate and i.condition is None or i.name == "barrier" for c in (a, b) for i in c)
    if b.n_qubits != n or a.n_clbits != b.n_clbits:
        return False, math.inf
    if not a.is_bound() or not b.is_bound():
        raise ValidationError("give every parameter a value first")
    if plain and n <= 10:
        x, y = (_columns(c) for c in (a, b))
        k = np.vdot(y, x)
        gap = float(np.abs(x - y * (k / abs(k) if abs(k) > 1e-12 else 1)).max())
        return gap <= tolerance, gap
    if n > max_qubits:
        return None, math.nan
    try:
        x, y = _state(a, np.eye(1 << n, dtype=complex)), _state(b, np.eye(1 << n, dtype=complex))
    except ResourceWarning:
        return None, math.nan
    gap = max((float(np.abs(x.get(k, 0) - np.asarray(y.get(k, 0))).max()) for k in {*x, *y}), default=0.0)
    return gap <= tolerance, gap


def _columns(c: CircuitIR) -> np.ndarray:
    """The matrix of a circuit of gates, by direct multiplication."""
    from .quantum.simulator import instruction_matrix
    n = c.n_qubits
    x = np.eye(1 << n, dtype=complex).reshape((2,) * n + (-1,))
    for i in c:
        if i.is_gate:
            k = len(i.qubits)
            m = np.asarray(instruction_matrix(i)).reshape((2,) * (2 * k))
            axes = [n - 1 - q for q in i.qubits]  # the first qubit is the highest bit of a gate matrix
            x = np.moveaxis(np.tensordot(m, x, (list(range(k, 2 * k)), axes)), range(k), axes)
    return x.reshape(1 << n, -1)


def correctness_board(compilers: Mapping[str, Compiler], circuits: Mapping[str, CircuitIR], *, repeats: int = 3, check: Callable[[CircuitIR, CircuitIR], tuple[bool | None, float]] = same_effect) -> list[dict[str, Any]]:
    """Every compiler on every circuit. ``seconds`` is the middle of ``repeats`` runs and includes the conversion to and from an SDK."""
    if type(repeats) is not int or not 1 <= repeats <= 100 or not compilers or not circuits:
        raise ValidationError("give compilers, circuits and 1 to 100 repeats")
    size = lambda c: (sum(i.is_gate and len(i.qubits) > 1 for i in c), sum(i.is_gate for i in c), c.depth())
    rows = []
    for title, circuit in circuits.items():
        for name, compiler in compilers.items():
            two, gates, depth = size(circuit)
            row: dict[str, Any] = {"circuit": title, "compiler": name, "status": "", "detail": "", "difference": None, "two_qubit_gates": (two, None), "gates": (gates, None), "depth": (depth, None), "seconds": None}
            rows.append(row)
            times = []
            try:
                for _ in range(repeats):
                    given = CircuitIR.from_dict(circuit.to_dict())
                    start = time.perf_counter()
                    out = compiler(given)
                    times.append(time.perf_counter() - start)
            except (SansqritError, NotImplementedError) as exc:
                row.update(status="refused", detail=f"{type(exc).__name__}: {exc}"[:200])
                continue
            except Exception as exc:
                row.update(status="failed", detail=f"{type(exc).__name__}: {exc}"[:200])
                continue
            same, gap = check(circuit, out)
            after = size(out)
            row.update(status="not checked" if same is None else "correct" if same else "approximate" if gap < 1e-4 else "wrong", difference=None if same is None else gap, seconds=statistics.median(times),
                       two_qubit_gates=(two, after[0]), gates=(gates, after[1]), depth=(depth, after[2]))
    return rows


def board_table(rows: Iterable[Mapping[str, Any]]) -> str:
    """The rows as a Markdown table, one per compiler and circuit, wrong results in bold."""
    out = ["| Circuit | Compiler | Result | Two-qubit gates | Gates | Depth | Time |", "|---|---|---|---|---|---|---|"]
    pair = lambda p: f"{p[0]} → {'–' if p[1] is None else p[1]}"
    for r in rows:
        if r["status"] not in STATUSES:
            raise ValidationError(f"unknown result {r['status']!r}")
        result = f"{'**wrong**' if r['status'] == 'wrong' else 'approximate'}, difference {r['difference']:.2g}" if r["status"] in {"wrong", "approximate"} else r["status"] + (f": {r['detail']}".replace("|", "/").replace("\n", " ") if r["detail"] else "")
        out.append(f"| {r['circuit']} | {r['compiler']} | {result} | {pair(r['two_qubit_gates'])} | {pair(r['gates'])} | {pair(r['depth'])} | {'–' if r['seconds'] is None else format(r['seconds'] * 1000, '.3g') + ' ms'} |")
    return "\n".join(out) + "\n"


__all__ = ["board_circuits", "board_compilers", "same_effect", "correctness_board", "board_table"]
