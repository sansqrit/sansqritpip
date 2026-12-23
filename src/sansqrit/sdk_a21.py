"""Execution bridges to Qiskit Aer, Cirq/qsim, Amazon Braket (local) and Stim.

All counts use Sansqrit's convention: a bitstring over classical bits with bit 0 rightmost. A circuit
without measurements is sampled on every qubit. No function here submits work to a remote service.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .interop import _need, _terminal_measurements, as_ir, build_cirq, build_qiskit, to_braket


def _check(c, shots: int, seed: int | None) -> None:
    if not c.is_bound():
        raise ValidationError("bind parameters before execution")
    if type(shots) != int or not 1 <= shots <= 1_000_000:
        raise ResourceLimitExceeded("shots must be between 1 and 1,000,000")
    if seed is not None and (type(seed) != int or seed < 0):
        raise ValidationError("seed must be a nonnegative integer")


def _measured(c):
    if any(i.name == "measure" for i in c):
        return c
    out = c.copy()
    out.n_clbits = max(out.n_clbits, out.n_qubits)
    return out.measure(list(range(out.n_qubits)), list(range(out.n_qubits)))


# ------------------------------------------------------------------ Aer
def _aer():
    aer = _need("qiskit_aer", "aer", "Qiskit Aer")
    return aer, _need("qiskit", "qiskit", "Qiskit")


def _aer_build(c, model):
    if model is None:
        return build_qiskit(c), None
    from qiskit_aer.noise import NoiseModel, ReadoutError
    from qiskit.quantum_info import Kraus

    def after(ins, qc):
        ks = model.channels.get(ins.name)
        if ks:
            if ks[0].shape != (1 << len(ins.qubits),) * 2:
                raise ValidationError("calibrated gate channel dimension mismatch")
            # Copies, because Aer before 0.17 reads matrices that are marked read-only in the wrong order and gives wrong results
            qc.append(Kraus([np.array(k) for k in ks]).to_instruction(), list(ins.qubits)[::-1])
    noise = NoiseModel()
    for q, a in model.readout.items():
        noise.add_readout_error(ReadoutError(np.asarray(a).T.tolist()), [q])
    return build_qiskit(c, after), noise


def run_aer(circuit, *, shots: int = 1024, seed: int | None = 0, model=None, method: str = "automatic") -> dict[str, Any]:
    """Sample on ``AerSimulator``. ``model`` is a :class:`sansqrit.noise_a11.NoiseModel`.

    ``instructions`` reports which exported operations Aer runs natively and which Qiskit had to
    decompose. An operation that cannot be translated raises before anything runs.
    """
    c = _measured(as_ir(circuit))
    _check(c, shots, seed)
    aer, qiskit = _aer()
    qc, noise = _aer_build(c, model)
    backend = aer.AerSimulator(method=method, noise_model=noise)
    native = set(backend.operation_names) | {"measure", "reset", "barrier", "if_else"}
    names = Counter(x.operation.name for x in qc.data)
    try:
        ready = qiskit.transpile(qc, backend, optimization_level=0)
    except Exception as exc:
        raise FeatureNotAvailableError(f"Aer cannot run this circuit: {exc}") from exc
    result = backend.run(ready, shots=shots, seed_simulator=seed).result()
    if not result.success:
        raise FeatureNotAvailableError(f"Aer refused the circuit: {result.status}")
    counts = {k.replace(" ", ""): int(v) for k, v in result.get_counts().items()}
    return {"counts": counts, "shots": shots, "seed": seed, "backend": "qiskit-aer", "version": aer.__version__,
            "method": result.results[0].metadata.get("method", method),
            "instructions": {"native": {k: v for k, v in names.items() if k in native},
                             "decomposed": {k: v for k, v in names.items() if k not in native}},
            "scope": "local Aer simulator; no hardware"}


def aer_density(circuit, model=None) -> np.ndarray:
    """Final density matrix from Aer (little-endian, averaged over measurement outcomes)."""
    c = as_ir(circuit)
    _check(c, 1, 0)
    if c.n_qubits > 8:
        raise ResourceLimitExceeded("density export is limited to 8 qubits")
    aer, qiskit = _aer()
    qc, noise = _aer_build(c, model)
    qc.save_density_matrix()
    backend = aer.AerSimulator(method="density_matrix", noise_model=noise)
    return np.asarray(backend.run(qiskit.transpile(qc, backend, optimization_level=0)).result().data()["density_matrix"])


# ------------------------------------------------------------------ Cirq / qsim
def _cirq_after(model):
    if model is None:
        return None
    import cirq

    def after(ins, qs):
        ks = model.channels.get(ins.name)
        if not ks:
            return []
        if ks[0].shape != (1 << len(ins.qubits),) * 2:
            raise ValidationError("calibrated gate channel dimension mismatch")
        return [cirq.KrausChannel(list(ks)).on(*qs)]
    return after


def _cirq_counts(result, n_clbits: int, shots: int) -> dict[str, int]:
    bits = np.zeros((shots, n_clbits), dtype=np.uint8)
    for key, rec in result.records.items():
        bits[:, int(key[1:])] = rec[:, -1, 0]  # a rewritten classical bit keeps its last value
    rows, n = np.unique(bits[:, ::-1], axis=0, return_counts=True)
    return {"".join(map(str, r)): int(k) for r, k in zip(rows, n)}


def run_cirq(circuit, *, shots: int = 1024, seed: int | None = 0, model=None, simulator: str = "cirq") -> dict[str, Any]:
    """Sample with ``cirq`` (state vector / noisy trajectories), ``density`` or ``qsim`` (needs qsimcirq)."""
    c = _measured(as_ir(circuit))
    _check(c, shots, seed)
    cirq = _need("cirq", "cirq", "Cirq")
    cc = build_cirq(c, _cirq_after(model), None if model is None else model.readout)
    if simulator == "cirq": sim = cirq.Simulator(seed=seed)
    elif simulator == "density": sim = cirq.DensityMatrixSimulator(seed=seed)
    elif simulator == "qsim": sim = _need("qsimcirq", "qsim", "qsim").QSimSimulator(seed=seed)
    else: raise ValidationError("simulator must be cirq, density or qsim")
    try:
        result = sim.run(cc, repetitions=shots)
    except (TypeError, ValueError, NotImplementedError) as exc:
        raise FeatureNotAvailableError(f"{simulator} cannot run this circuit: {exc}") from exc
    return {"counts": _cirq_counts(result, c.n_clbits, shots), "shots": shots, "seed": seed, "backend": simulator,
            "version": cirq.__version__, "scope": "local Cirq-compatible simulator; no hardware"}


def cirq_density(circuit, model=None) -> np.ndarray:
    """Final density matrix from Cirq, converted to Sansqrit's little-endian order. Gate-only circuits."""
    c = as_ir(circuit)
    _check(c, 1, 0)
    if c.n_qubits > 8:
        raise ResourceLimitExceeded("density export is limited to 8 qubits")
    if any(not i.is_gate and i.name != "barrier" for i in c):
        raise FeatureNotAvailableError("cirq_density accepts gate-only circuits")
    cirq = _need("cirq", "cirq", "Cirq")
    n = c.n_qubits
    r = cirq.DensityMatrixSimulator(dtype=np.complex128).simulate(build_cirq(c, _cirq_after(model)),
                                                                  qubit_order=cirq.LineQubit.range(n)).final_density_matrix
    axes = list(range(n))[::-1]
    return r.reshape((2,) * (2 * n)).transpose(axes + [n + a for a in axes]).reshape(1 << n, 1 << n)


def cirq_sweep(circuit, rows: Sequence[Mapping[str, float]], *, simulator: str = "cirq") -> list[dict[str, float]]:
    """Exact probabilities for each parameter row, sent to Cirq/qsim as one symbolic sweep."""
    c = as_ir(circuit)
    if any(not i.is_gate and i.name != "barrier" for i in c):
        raise FeatureNotAvailableError("parameter sweeps accept gate-only circuits")
    names = {p.name for p in c.parameters}
    rows = [dict(r) for r in rows]
    if not 1 <= len(rows) <= 10000 or c.n_qubits > 20:
        raise ResourceLimitExceeded("sweep supports 1-10000 rows and 20 qubits")
    if any(set(r) != names for r in rows):
        raise ValidationError(f"every row must bind exactly {sorted(names)}")
    cirq = _need("cirq", "cirq", "Cirq")
    if simulator == "cirq": sim = cirq.Simulator(dtype=np.complex128)
    elif simulator == "qsim": sim = _need("qsimcirq", "qsim", "qsim").QSimSimulator()
    else: raise ValidationError("simulator must be cirq or qsim")
    n = c.n_qubits
    out = []
    for r in sim.simulate_sweep(build_cirq(c), [cirq.ParamResolver(x) for x in rows], qubit_order=cirq.LineQubit.range(n)):
        p = np.abs(np.asarray(r.final_state_vector)) ** 2
        out.append({format(i, f"0{n}b")[::-1]: float(v) for i, v in enumerate(p) if v > 1e-12})
    return out


# ------------------------------------------------------------------ Braket
def run_braket_local(circuit, *, shots: int = 1024) -> dict[str, Any]:
    """Run on the Braket ``LocalSimulator``. ``shots=0`` returns exact probabilities instead of counts.

    Braket's local simulator takes no seed. Device ARNs are refused by design: cloud submission costs
    money and must be written explicitly by the caller with the AWS SDK.
    """
    c = as_ir(circuit)
    if shots:
        _check(c, shots, None)
    devices = _need("braket.devices", "braket", "Amazon Braket SDK")
    meas = _terminal_measurements(c, "Braket") or {q: q for q in range(c.n_qubits)}
    width = c.n_clbits if any(i.name == "measure" for i in c) else c.n_qubits
    bc = to_braket(c, measure=False)

    def key(bits: str) -> str:
        return "".join(bits[meas[b]] if b in meas else "0" for b in reversed(range(width)))
    if shots == 0:
        bc.probability()
        p = np.asarray(devices.LocalSimulator().run(bc, shots=0).result().values[0])
        probs: Counter = Counter()
        for i, v in enumerate(p):
            if v > 1e-12:
                probs[key(format(i, f"0{c.n_qubits}b"))] += float(v)
        return {"probabilities": dict(probs), "shots": 0, "backend": "braket-local", "scope": "local simulator; no cloud call"}
    raw = devices.LocalSimulator().run(bc, shots=shots).result().measurement_counts
    counts: Counter = Counter()
    for bits, v in raw.items():
        counts[key(bits)] += int(v)
    return {"counts": dict(counts), "shots": shots, "backend": "braket-local", "scope": "local simulator; no cloud call"}


# ------------------------------------------------------------------ Stim
_STIM = {"I": "I", "X": "X", "Y": "Y", "Z": "Z", "H": "H", "S": "S", "Sdg": "S_DAG", "SX": "SQRT_X", "SXdg": "SQRT_X_DAG",
         "CNOT": "CX", "CZ": "CZ", "CY": "CY", "SWAP": "SWAP", "iSWAP": "ISWAP", "MS": "SQRT_XX"}


def to_stim(circuit):
    """Exact Stim circuit for Clifford IR with measurement, reset and Pauli feed-forward.

    Global phase is not tracked by Stim. Non-Clifford gates, and conditions on anything but X, Y or Z,
    raise ``FeatureNotAvailableError``.
    """
    c = as_ir(circuit)
    stim = _need("stim", "qec", "Stim")
    out = stim.Circuit()
    last: dict[int, int] = {}
    total = 0
    for ins in c:
        q = list(ins.qubits)
        if ins.name == "barrier":
            out.append("TICK")
            continue
        if ins.condition is not None:
            bit, val = ins.condition
            if ins.name not in {"X", "Y", "Z"}:
                raise FeatureNotAvailableError("Stim feed-forward supports X, Y and Z only")
            if val == 0:
                out.append(ins.name, q)
            if bit in last:  # unwritten bits read zero
                out.append("C" + ins.name, [stim.target_rec(last[bit] - total), q[0]])
            continue
        if ins.name == "measure":
            out.append("M", q)
            for b in ins.clbits:
                last[b] = total
                total += 1
        elif ins.name == "reset": out.append("R", q)
        elif ins.name in _STIM: out.append(_STIM[ins.name], q)
        else: raise FeatureNotAvailableError(f"{ins.name} is not a supported Clifford gate for Stim export")
    return out


def run_stim(circuit, *, shots: int = 1024, seed: int | None = 0) -> dict[str, Any]:
    """Sample a Clifford circuit with Stim."""
    c = _measured(as_ir(circuit))
    _check(c, shots, seed)
    sc = to_stim(c)
    last: dict[int, int] = {}
    k = 0
    for i in c:
        if i.name == "measure":
            for b in i.clbits:
                last[b] = k
                k += 1
    raw = sc.compile_sampler(seed=seed).sample(shots).astype(np.uint8)
    bits = np.zeros((shots, c.n_clbits), np.uint8)
    for b, j in last.items():
        bits[:, b] = raw[:, j]
    rows, n = np.unique(bits[:, ::-1], axis=0, return_counts=True)
    return {"counts": {"".join(map(str, r)): int(v) for r, v in zip(rows, n)}, "shots": shots, "seed": seed, "backend": "stim",
            "scope": "Clifford circuits only"}


__all__ = ["run_aer", "aer_density", "run_cirq", "cirq_density", "cirq_sweep", "run_braket_local", "to_stim", "run_stim"]
