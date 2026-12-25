"""Device snapshots, compilation for them, and a noisy replay (AR-216, CG-005, GL-104).

    snap = snapshot("fake_sherbrooke")          # IBM calibration as published in qiskit-ibm-runtime; save_snapshot() keeps it
    out = compile_for(circuit, snap)             # placed, routed and rewritten into the device's gates, with a report
    run_snapshot(circuit, snap, shots=2000, seed=1)["counts"]

A snapshot is a copy of calibration figures of one day. Nothing here talks to a device, and the noise model (a random
Pauli after a gate, flipped readout bits) is much simpler than hardware.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .compiler import CompilerTarget, compile_circuit
from .compiler_a14 import route_candidates
from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from .quantum.circuit_ir import CircuitIR
from .quantum.simulator import circuit_unitary, equivalent
from .synthesis_a22 import native_set, translate_basis

__all__ = ["check_conformance", "compile_for", "load_snapshot", "run_snapshot", "save_snapshot", "snapshot"]

_NAMES = {"rz": "Rz", "sx": "SX", "x": "X", "ecr": "ECR", "cz": "CZ", "cx": "CNOT", "rx": "Rx", "ry": "Ry", "rzz": "RZZ"}
_MEASURE_ERROR = "measure"


def _digest(body: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def snapshot(backend: Any) -> dict[str, Any]:
    """Gates, connections, errors and durations of a backend: a Qiskit ``BackendV2`` or the name of a fake one."""
    if isinstance(backend, str):
        try:
            from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2
        except ImportError:
            raise FeatureNotAvailableError("named snapshots need the package qiskit-ibm-runtime") from None
        found = [b for b in FakeProviderForBackendV2().backends() if b.name == backend]
        if not found:
            raise ValidationError(f"qiskit-ibm-runtime has no snapshot called {backend!r}")
        backend = found[0]
    target = backend.target
    gates: dict[str, list] = {}
    for name in sorted(target.operation_names):
        if name != _MEASURE_ERROR and name not in _NAMES:
            continue  # control flow, delays and resets are not used here
        entries = []
        for qubits, props in sorted((q, p) for q, p in target[name].items() if q is not None):
            error = getattr(props, "error", None)
            duration = getattr(props, "duration", None)
            if error is not None and error >= 1:
                continue  # marked as not working in this calibration
            entries.append([list(qubits), error, duration])
        gates[_NAMES.get(name, name)] = entries
    date = None
    try:
        properties = backend.properties()
        date = properties.last_update_date.isoformat() if properties else None
    except Exception:  # some snapshots carry no date
        pass
    body = {"schema": "sansqrit.device-snapshot/1", "name": backend.name, "qubits": backend.num_qubits, "calibrated": date, "gates": gates}
    return {**body, "sha256": _digest(body)}


def _checked(snap: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(snap, Mapping) or snap.get("schema") != "sansqrit.device-snapshot/1":
        raise ValidationError("this is not a device snapshot")
    if _digest({k: v for k, v in snap.items() if k != "sha256"}) != snap.get("sha256"):
        raise VerificationError("the snapshot was changed after it was made")
    return snap


def save_snapshot(snap: Mapping[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(_checked(snap), sort_keys=True), encoding="utf-8")


def load_snapshot(path: str | Path) -> dict[str, Any]:
    return dict(_checked(json.loads(Path(path).read_text(encoding="utf-8"))))


def _device(snap):
    """Basis names, {(a, b): error} of the two-qubit gate (directed), per-gate figures."""
    gates = snap["gates"]
    two = next((g for g in ("ECR", "CZ", "CNOT") if gates.get(g)), None)
    if two is None:
        raise ValidationError("the snapshot has no two-qubit gate that is supported")
    basis = frozenset(g for g in gates if g in ("Rz", "SX", "X", "Rx", "Ry")) | {two}
    native = native_set(basis)
    if native is None:
        raise ValidationError(f"the gates {sorted(basis)} are not a supported set")
    figures = {(g, tuple(q)): (e or 0.0, d or 0.0) for g, entries in gates.items() for q, e, d in entries}
    edges = {tuple(q): e or 0.0 for q, e, _ in gates[two]}
    return basis, native, two, edges, figures


def _region(n: int, edges: Mapping[tuple, float], figures) -> list[int]:
    """A connected set of ``n`` qubits with small errors, grown greedily from every starting point."""
    link: dict[int, dict[int, float]] = {}
    for (a, b), e in edges.items():
        for x, y in ((a, b), (b, a)):
            link.setdefault(x, {})[y] = min(e, link.get(x, {}).get(y, 1.0))
    if n == 1:
        return [min(link or {0: {}}, key=lambda q: figures.get((_MEASURE_ERROR, (q,)), (0.0,))[0])]
    best: tuple[float, list[int]] | None = None
    for start in sorted(link):
        chosen, cost = [start], figures.get((_MEASURE_ERROR, (start,)), (0.0,))[0]
        while len(chosen) < n:
            options = [(e + figures.get((_MEASURE_ERROR, (y,)), (0.0,))[0], y)
                       for x in chosen for y, e in link[x].items() if y not in chosen]
            if not options:
                break
            extra, qubit = min(options)
            chosen.append(qubit)
            cost += extra
        if len(chosen) == n and (best is None or cost < best[0]):
            best = (cost, chosen)
    if best is None:
        raise ResourceLimitExceeded(f"the device has no connected group of {n} working qubits")
    return best[1]


def _stats(c: CircuitIR) -> dict[str, int]:
    return {"gates": len(c), "two_qubit_gates": sum(len(i.qubits) == 2 for i in c), "depth": c.depth()}


def compile_for(circuit: CircuitIR, snap: Mapping[str, Any], *, verify: bool = True) -> dict[str, Any]:
    """The circuit on chosen physical qubits, in the device's own gates and directions.

    Wire ``i`` of the result is physical qubit ``physical[i]``; logical and result wires carry the same numbers.
    """
    started = time.perf_counter()
    if not isinstance(circuit, CircuitIR) or not 1 <= circuit.n_qubits <= 64 or len(circuit) > 2000:
        raise ResourceLimitExceeded("give a circuit of 1 to 64 qubits and at most 2000 gates")
    if not circuit.is_bound() or any(not i.is_gate or i.condition for i in circuit):
        raise ValidationError("give a circuit of gates with all angles set, without measurements or conditions")
    snap = _checked(snap)
    basis, native, two, edges, figures = _device(snap)
    n = circuit.n_qubits
    if n > snap["qubits"]:
        raise ResourceLimitExceeded(f"the device has {snap['qubits']} qubits")
    physical = _region(n, edges, figures)
    local = {q: i for i, q in enumerate(physical)}
    directed = {(local[a], local[b]) for a, b in edges if a in local and b in local}
    links = {tuple(sorted((local[a], local[b]))): min(e, 0.999) for (a, b), e in edges.items() if a in local and b in local}
    lowered = compile_circuit(circuit, target=CompilerTarget(basis=frozenset({"Rz", "SX", "X", "CNOT"})), optimize=True).circuit
    routed = route_candidates(lowered, sorted(links), link_errors=links, verify=False, max_ops=20000)["selected"]["circuit"] if n > 1 else lowered
    result, _ = translate_basis(routed, native, directed_edges=directed)
    check = "not checked: more than 10 qubits"
    if verify and n <= 10:
        if not equivalent(circuit, result, up_to_global_phase=True):
            raise VerificationError("the compiled circuit does not match the given one")
        check = "unitary equal up to global phase"
    wrong = check_conformance(result, snap, physical)
    if wrong:
        raise VerificationError("; ".join(wrong[:3]))
    success, clock = 1.0, [0.0] * n
    for i in result:
        error, duration = figures.get((i.name, tuple(physical[q] for q in i.qubits)), (0.0, 0.0))
        success *= 1.0 - error
        end = max(clock[q] for q in i.qubits) + duration
        for q in i.qubits:
            clock[q] = end
    success *= math.prod(1.0 - figures.get((_MEASURE_ERROR, (q,)), (0.0, 0.0))[0] for q in physical)
    return {"circuit": result, "physical": physical,
            "report": {"device": snap["name"], "calibrated": snap["calibrated"], "snapshot_sha256": snap["sha256"],
                       "given": _stats(circuit), "compiled": _stats(result), "equivalence": check,
                       "estimated_success": success, "estimated_duration_seconds": max(clock),
                       "compile_seconds": time.perf_counter() - started}}


def check_conformance(circuit: CircuitIR, snap: Mapping[str, Any], physical) -> list[str]:
    """Every gate the device does not offer on the qubits where it is placed."""
    _, _, _, _, figures = _device(snap)
    wrong = []
    for k, i in enumerate(circuit):
        place = tuple(physical[q] for q in i.qubits)
        if (i.name, place) not in figures:
            wrong.append(f"gate {k} ({i.name}) is not offered on physical qubits {list(place)}")
    return wrong


def run_snapshot(circuit: CircuitIR, snap: Mapping[str, Any], *, shots: int = 1024, seed: int = 0, trajectories: int = 200,
                 max_seconds: float | None = None) -> dict[str, Any]:
    """Counts of the compiled circuit with the snapshot's errors. The same seed gives the same counts. Costs nothing."""
    if circuit.n_qubits > 14 or not 1 <= shots <= 1_000_000 or not 1 <= trajectories <= 10_000:
        raise ResourceLimitExceeded("replay takes at most 14 qubits, 1,000,000 shots and 10,000 trajectories")
    started = time.perf_counter()
    compiled = compile_for(circuit, snap, verify=False)
    out, physical = compiled["circuit"], compiled["physical"]
    _, _, _, _, figures = _device(snap)
    n = circuit.n_qubits
    rng = np.random.default_rng(seed)
    matrices = []
    for i in out:
        one = CircuitIR(len(i.qubits))
        one.append(i.name, list(range(len(i.qubits))), i.params)
        matrices.append((circuit_unitary(one), list(i.qubits), figures.get((i.name, tuple(physical[q] for q in i.qubits)), (0.0, 0.0))[0]))
    paulis = [np.array(m, dtype=complex) for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
    flips = np.array([figures.get((_MEASURE_ERROR, (q,)), (0.0, 0.0))[0] for q in physical])

    def apply(state, matrix, wires):
        k = len(wires)
        axes = [n - 1 - w for w in reversed(wires)]  # little-endian: the first wire is the lowest bit
        moved = np.moveaxis(state, axes, range(k))
        shape = moved.shape
        moved = (matrix @ moved.reshape(1 << k, -1)).reshape(shape)
        return np.moveaxis(moved, range(k), axes)

    def final(noisy: bool):
        state = np.zeros((2,) * n, dtype=complex)
        state[(0,) * n] = 1.0
        for matrix, wires, error in matrices:
            state = apply(state, matrix, wires)
            if noisy and error and rng.random() < error:
                choice = int(rng.integers(1, 4 ** len(wires)))  # any product of Paulis except all identity
                for w in wires:
                    choice, which = divmod(choice, 4)
                    if which:
                        state = apply(state, paulis[which - 1], [w])
        p = np.abs(state.reshape(-1)) ** 2
        return p / p.sum()

    counts: dict[str, int] = {}
    groups = min(trajectories, shots)
    for k in range(groups):
        share = shots // groups + (k < shots % groups)
        drawn = rng.choice(1 << n, size=share, p=final(True))
        bits = (drawn[:, None] >> np.arange(n)) & 1
        bits ^= rng.random(bits.shape) < flips
        for value in (bits << np.arange(n)).sum(axis=1):
            key = format(int(value), f"0{n}b")
            counts[key] = counts.get(key, 0) + 1
    seconds = time.perf_counter() - started
    if max_seconds is not None and seconds > max_seconds:
        raise ResourceLimitExceeded(f"the replay took {seconds:.2f} s, more than the budget of {max_seconds} s")
    ideal = final(False)
    return {"counts": dict(sorted(counts.items())), "ideal": {format(i, f"0{n}b"): float(p) for i, p in enumerate(ideal) if p > 1e-12},
            "report": compiled["report"], "seconds": seconds, "charge": 0.0, "seed": seed}
