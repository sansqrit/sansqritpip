"""Stim memory experiments built from Sansqrit's own code definitions, decoded with PyMatching."""
from __future__ import annotations

from typing import Any

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .interop import _need
from .qec import StabilizerCode, _parse_pauli_term, get_code


def memory_circuit(code: StabilizerCode | str, *, rounds: int = 3, data_error: float = 0.01, measure_error: float = 0.0,
                   basis: str = "Z"):
    """``stim.Circuit`` that prepares, repeatedly checks and reads out one logical qubit.

    Data qubits are depolarized before every round; ancilla readout flips with ``measure_error``. Detectors
    and the logical observable come from the code's stabilizers and logical operator. CSS codes only.
    """
    stim = _need("stim", "qec", "Stim")
    code = get_code(code) if isinstance(code, str) else code
    if type(rounds) != int or not 1 <= rounds <= 1000 or code.n > 1000:
        raise ResourceLimitExceeded("memory experiment supports 1-1000 rounds and 1000 data qubits")
    if basis not in {"X", "Z"} or not 0 <= data_error <= 0.75 or not 0 <= measure_error <= 0.5:
        raise ValidationError("basis must be X or Z and error rates must be probabilities")
    checks = [_parse_pauli_term(s) for s in code.stabilizers]
    if any({p for p, _ in s} not in ({"X"}, {"Z"}) for s in checks):
        raise FeatureNotAvailableError(f"{code.name} is not a CSS code")
    logical = _parse_pauli_term(code.logical_x if basis == "X" else code.logical_z)
    if {p for p, _ in logical} != {basis}:
        raise FeatureNotAvailableError("logical operator does not match the memory basis")
    n, m = code.n, len(checks)
    data, anc = list(range(n)), list(range(n, n + m))
    x_anc = [a for a, s in zip(anc, checks) if s[0][0] == "X"]
    c = stim.Circuit()
    c.append("R" if basis == "Z" else "RX", data)
    c.append("R", anc)
    for r in range(rounds):
        c.append("TICK")
        if data_error:
            c.append("DEPOLARIZE1", data, data_error)
        if x_anc:
            c.append("H", x_anc)
        for a, s in zip(anc, checks):
            for p, q in s:
                c.append("CX", [q, a] if p == "Z" else [a, q])
        if x_anc:
            c.append("H", x_anc)
        if measure_error:
            c.append("X_ERROR", anc, measure_error)
        c.append("MR", anc)
        for k, s in enumerate(checks):
            now = stim.target_rec(k - m)
            if r:
                c.append("DETECTOR", [now, stim.target_rec(k - 2 * m)], [k, r])
            elif s[0][0] == basis:
                c.append("DETECTOR", [now], [k, 0])
    c.append("M" if basis == "Z" else "MX", data)
    for k, s in enumerate(checks):
        if s[0][0] == basis:
            c.append("DETECTOR", [stim.target_rec(q - n) for _, q in s] + [stim.target_rec(k - m - n)], [k, rounds])
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(q - n) for _, q in logical], 0)
    return c


def matching_from_dem(dem):
    """Build a PyMatching decoder; errors that flip more than two detectors must already be decomposed."""
    pymatching = _need("pymatching", "qec", "PyMatching")
    for ins in dem.flattened():
        if ins.type != "error":
            continue
        width = 0
        for t in [*ins.targets_copy(), None]:
            if t is None or t.is_separator():
                if width > 2:
                    raise FeatureNotAvailableError("detector error model has a correlated error on more than two detectors; "
                                                   "matching cannot represent it")
                width = 0
            elif t.is_relative_detector_id():
                width += 1
    return pymatching.Matching.from_detector_error_model(dem)


def decode_memory(circuit, *, shots: int = 10000, seed: int = 0) -> dict[str, Any]:
    """Sample a Stim circuit, decode with MWPM and report the logical error rate with a 95% Wilson interval."""
    from .qec_a9 import wilson
    if type(shots) != int or not 1 <= shots <= 10_000_000:
        raise ResourceLimitExceeded("shot budget")
    try:
        dem = circuit.detector_error_model(decompose_errors=True)
    except ValueError as exc:
        raise FeatureNotAvailableError("Stim cannot decompose this circuit's errors into matchable pairs") from exc
    matching = matching_from_dem(dem)
    det, obs = circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    wrong = int(np.any(matching.decode_batch(det) != obs, axis=1).sum())
    return {"logical_errors": wrong, "shots": shots, "logical_error_rate": wrong / shots, "interval95": wilson(wrong, shots),
            "raw_observable_flips": int(np.any(obs, axis=1).sum()), "detectors": circuit.num_detectors, "seed": seed,
            "decoder": "pymatching-mwpm", "scope": "simulated Pauli noise; not a hardware or threshold claim"}


__all__ = ["memory_circuit", "matching_from_dem", "decode_memory"]
