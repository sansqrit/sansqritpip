"""Reduce device errors in measured averages, and always show the uncorrected values next to the corrected ones.

    run = model_runner(record)                        # or ibm_runner(IBMQuantum(), "ibm_fez")
    r = corrected_averages(circuit, {"ZZ": {0: "Z", 1: "Z"}}, run, shots=4000, scales=(1, 3, 5))
    r["averages"]["ZZ"]                               # {"raw": {...}, "readout": {...}, "corrected": {...}}, each with its standard error
    r["shots"]                                        # what each part cost

Two corrections are made. Readout errors are measured with two extra circuits and removed, assuming that qubits are read independently.
Gate errors are extrapolated: every two-qubit gate is repeated 3, 5, ... times, and a line or parabola through the results is read at zero.
Both rest on assumptions about the noise. A corrected value can be further from the truth than the raw one, and its standard error is larger.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .device_a24 import DeviceRecord, emulate_device
from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError, VerificationError
from .quantum.circuit_ir import CircuitIR

#: gets circuits and shots, returns counts for each circuit
Runner = Callable[[Sequence[CircuitIR], int], Sequence[Mapping[str, int]]]
_SELF_INVERSE = {"CNOT", "CZ", "SWAP", "ECR", "CY", "CH"}


def fold_pairs(circuit: CircuitIR, times: int) -> CircuitIR:
    """The same circuit with every two-qubit gate G replaced by G G† G ... (``times`` gates, odd). Barriers stop compilers from removing them."""
    if type(times) is not int or not 1 <= times <= 15 or times % 2 == 0:
        raise ValidationError("a gate can be repeated 1, 3, 5, ... 15 times")
    out = CircuitIR(circuit.n_qubits, circuit.n_clbits, [], circuit.name, dict(circuit.metadata), circuit.global_phase)
    for i in circuit:
        out.instructions.append(i)
        if i.is_gate and len(i.qubits) > 1:
            if i.condition is not None:
                raise FeatureNotAvailableError("gates that depend on a measured bit cannot be repeated")
            if i.name in _SELF_INVERSE:
                back = [i]
            else:
                one = CircuitIR(circuit.n_qubits)
                one.instructions.append(i)
                back = list(one.inverse())
            for k in range(1, times):
                out.barrier(*i.qubits)
                out.instructions += back if k % 2 else [i]
    return out


def _bases(observables: Mapping[str, Mapping[int, str]], n: int) -> list[tuple[dict[int, str], list[str]]]:
    """Few settings of the measurement that cover all observables, each with the names it serves."""
    groups: list[tuple[dict[int, str], list[str]]] = []
    for name, o in observables.items():
        if not isinstance(o, Mapping) or not o or any(type(q) is not int or not 0 <= q < n or p not in {"X", "Y", "Z"} for q, p in o.items()):
            raise ValidationError(f"{name}: an observable maps qubits to X, Y or Z")
        for basis, names in groups:
            if all(basis.get(q, p) == p for q, p in o.items()):
                basis.update(o)
                names.append(name)
                break
        else:
            groups.append((dict(o), [name]))
    return groups


def _mean(counts: np.ndarray, keys: np.ndarray, qubits: Sequence[int], weights: np.ndarray) -> float:
    value = np.ones(len(keys))
    for q in qubits:
        value *= weights[q][keys >> q & 1]
    return float(value @ counts / counts.sum())


def corrected_averages(circuit: CircuitIR, observables: Mapping[str, Mapping[int, str]], run: Runner, *, shots: int = 4000, scales: Sequence[int] = (1, 3, 5), degree: int = 1,
                       readout: bool = True, prepare: Callable[[CircuitIR], CircuitIR] | None = None, resamples: int = 200, seed: int = 0) -> dict[str, Any]:
    """Averages of Pauli products: ``raw``, after ``readout`` correction, and ``corrected`` with extrapolation, each ``{"value", "error"}``.

    ``shots`` is the number for each circuit. ``prepare`` compiles a circuit for the device before its gates are repeated.
    The standard errors come from redrawing all counts, those of the readout calibration included. They do not cover wrong assumptions.
    """
    if any(not i.is_gate and i.name != "barrier" for i in circuit) or not circuit.is_bound():
        raise ValidationError("give a circuit of gates only, with a value for every parameter; the measurements are added here")
    n, scales = circuit.n_qubits, [int(s) for s in scales]
    if not observables or type(shots) is not int or not 1 <= shots <= 1_000_000 or not 20 <= resamples <= 5000 or n > 60:
        raise ValidationError("give at least one observable, 1 to 1,000,000 shots, 20 to 5,000 resamples and at most 60 qubits")
    if not scales or scales[0] != 1 or sorted(set(scales)) != scales or not 1 <= degree <= 2 or len(scales) > 1 and len(scales) <= degree:
        raise ValidationError("scales start with 1 and rise, and a line needs two of them, a parabola three")
    prepare = prepare or (lambda c: c)
    groups, circuits = _bases(observables, n), []
    everything = list(range(n))

    def measured(c: CircuitIR) -> CircuitIR:
        out = CircuitIR(n, n, list(c.instructions), circuit.name, {}, c.global_phase)
        return out.measure(everything, everything)
    if readout:
        ones = CircuitIR(n)
        for q in everything:
            ones.x(q)
        circuits += [measured(CircuitIR(n)), measured(prepare(ones))]
    for basis, _ in groups:
        c = circuit.copy()
        for q, p in sorted(basis.items()):
            if p == "Y":
                c.sdg(q)
            if p != "Z":
                c.h(q)
        ready = prepare(c)
        circuits += [measured(fold_pairs(ready, s)) for s in scales]
    answers = list(run(circuits, shots))
    if len(answers) != len(circuits):
        raise VerificationError("the runner returned another number of results than circuits")
    data = []
    for a in answers:
        if not a or any(not isinstance(k, str) or len(k) != n or set(k) - {"0", "1"} for k in a) or sum(a.values()) != shots:
            raise VerificationError("the runner returned counts that do not fit the circuits and shots")
        data.append((np.array([int(k, 2) for k in a], dtype=np.int64), np.array(list(a.values()), dtype=float)))
    plain = np.tile([1.0, -1.0], (n, 1))
    x = np.array(scales, float)
    # weights of a least-squares polynomial at zero
    at_zero = np.linalg.pinv(np.vander(x, min(degree, len(x) - 1) + 1, increasing=True))[0]

    def rates(counts: Sequence[np.ndarray]) -> np.ndarray:
        """For each qubit: chance to read 1 after 0, and 0 after 1."""
        out = np.empty((n, 2))
        for q in everything:
            out[q] = (counts[0] @ (data[0][0] >> q & 1) / counts[0].sum(), counts[1] @ (1 - (data[1][0] >> q & 1)) / counts[1].sum())
        return out

    def evaluate(counts: Sequence[np.ndarray]) -> dict[str, tuple[float, float, float]]:
        weights = plain
        if readout:
            u, d = rates(counts).T
            det = 1 - u - d
            if (det < 0.1).any():
                raise ValidationError("the readout of a qubit is too poor to correct; leave readout=False")
            weights = np.stack([(1 - d + u) / det, -(1 - u + d) / det], axis=1)
        first, out = 2 if readout else 0, {}
        for g, (_, names) in enumerate(groups):
            for name in names:
                qubits, at = list(observables[name]), first + g * len(scales)
                better = [_mean(counts[at + k], data[at + k][0], qubits, weights) for k in range(len(scales))]
                out[name] = (_mean(counts[at], data[at][0], qubits, plain), better[0], float(at_zero @ better))
        return out
    value = evaluate([c for _, c in data])
    rng = np.random.default_rng(seed)
    again = [evaluate([rng.multinomial(shots, c / c.sum()).astype(float) for _, c in data]) for _ in range(resamples)]
    averages = {}
    for name in observables:
        spread = np.std([a[name] for a in again], axis=0, ddof=1)
        row = {k: {"value": float(v), "error": float(max(e, 1 / shots))} for k, v, e in zip(("raw", "readout", "corrected"), value[name], spread)}
        if not readout:
            row.pop("readout")
        averages[name] = row
    each = {"raw": len(groups) * shots, "readout calibration": 2 * shots * readout, "repeated gates": len(groups) * (len(scales) - 1) * shots}
    steps = [t for t, yes in (("readout errors removed, qubits read independently", readout), (f"two-qubit gates repeated {', '.join(map(str, scales))} times, {'a parabola' if degree == 2 else 'a line'} through the results read at zero", len(scales) > 1)) if yes]
    return {"averages": averages, "shots": {**each, "total": len(circuits) * shots}, "corrections": steps, "readout_rates": rates([c for _, c in data]).tolist() if readout else None,
            "scales": scales, "scope": "a corrected value can be further from the truth than the raw one if the assumptions about the noise do not hold"}


def model_runner(device: DeviceRecord, *, seed: int = 0, **options: Any) -> Runner:
    """Runs circuits on the model of a device, exactly as they are written. Pass ``prepare=device.profile...`` to ``corrected_averages`` for gates it does not have."""
    rng = np.random.default_rng(seed)

    def run(circuits: Sequence[CircuitIR], shots: int) -> list[dict[str, int]]:
        out = []
        for c in circuits:
            p = emulate_device(c, device, compile=False, **options)["probabilities"]
            draw = rng.multinomial(shots, np.array(list(p.values())) / sum(p.values()))
            out.append({k: int(v) for k, v in zip(p, draw) if v})
        return out
    return run


def ibm_runner(client: Any, backend: str, *, max_shots_total: int, timeout: float | None = None, **options: Any) -> Runner:
    """Sends all circuits as one job to an IBM Quantum device and waits. This uses quantum time of the account.

    ``max_shots_total`` limits the whole job; more is refused before anything is sent.
    """
    if type(max_shots_total) is not int or max_shots_total < 1:
        raise ValidationError("give the largest number of shots this may use")

    def run(circuits: Sequence[CircuitIR], shots: int) -> list[dict[str, int]]:
        if len(circuits) * shots > max_shots_total:
            raise ResourceLimitExceeded(f"{len(circuits)} circuits with {shots} shots are {len(circuits) * shots} in total, the limit is {max_shots_total}")
        job = client.submit(list(circuits), backend=backend, shots=shots, **options)["job"]
        return [p["counts"] for p in client.result(job, timeout=timeout)["programs"]]
    return run


__all__ = ["Runner", "fold_pairs", "corrected_averages", "model_runner", "ibm_runner"]
