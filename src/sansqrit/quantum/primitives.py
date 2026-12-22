"""Sampler and Estimator primitives (register V2-021, V2-004, V2-166, FP-08).

Both report honest uncertainty: the Estimator returns a standard error that is
0 for exact (shots=None) evaluation and the shot-noise estimate otherwise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from ..errors import UnboundParameterError, ValidationError
from .circuit_ir import CircuitIR
from .observables import PauliSum
from .simulator import StatevectorSimulator


@dataclass
class SamplerResult:
    counts: list[dict[str, int]]
    shots: int
    backend: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def quasi_dists(self) -> list[dict[str, float]]:
        return [{k: v / self.shots for k, v in c.items()} for c in self.counts]


@dataclass
class EstimatorResult:
    values: list[float]
    std_errors: list[float]
    shots: int | None
    backend: str
    exact: bool
    metadata: dict[str, Any] = field(default_factory=dict)


def _bind(circuit: CircuitIR, values: Mapping | Sequence[float] | None) -> CircuitIR:
    c = circuit.bind(values) if values is not None else circuit
    if not c.is_bound():
        raise UnboundParameterError(f"circuit has unbound parameters {[p.name for p in c.parameters]}")
    return c


class Sampler:
    """Sample bitstrings from circuits on a chosen backend (default: dense reference)."""

    def __init__(self, backend: str = "statevector", *, seed: int | None = None, **options: Any) -> None:
        self.backend = backend
        self.seed = seed
        self.options = options

    def run(self, circuits: CircuitIR | Sequence[CircuitIR], parameter_values: Any = None, *, shots: int = 1024) -> SamplerResult:
        circs = [circuits] if isinstance(circuits, CircuitIR) else list(circuits)
        if parameter_values is not None and isinstance(circuits, CircuitIR):
            parameter_values = [parameter_values]
        vals = [None] * len(circs) if parameter_values is None else parameter_values
        if len(vals) != len(circs):
            raise ValidationError("parameter batch size differs from circuit count")
        counts = []
        for k, (c, v) in enumerate(zip(circs, vals)):
            c = _bind(c, v)
            seed = None if self.seed is None else self.seed + k
            if self.backend == "statevector":
                counts.append(StatevectorSimulator(seed=seed).run(c, shots))
            elif self.backend in {"auto", "matrix", "matrix-sparse", "matrix-dense"}:
                from ..emulator import Emulator
                backend = {"matrix-sparse":"sparse","matrix-dense":"dense"}.get(self.backend,"auto")
                counts.append(Emulator(**self.options).run(c, shots=shots, seed=seed, backend=backend).counts)
            else:
                counts.append(_legacy_counts(c, self.backend, shots, seed, **self.options))
        return SamplerResult(counts, shots, self.backend)


def _legacy_counts(c: CircuitIR, backend: str, shots: int, seed: int | None, **options: Any) -> dict[str, int]:
    if any(i.name in {"measure", "reset", "unitary"} or i.condition for i in c.instructions):
        raise ValidationError(f"backend {backend!r} via the legacy engine supports gate-only circuits; use backend='statevector'")
    legacy = c.to_legacy()
    eng = legacy.run(backend=backend, seed=seed, **options)
    return eng.measure_all(shots)


class Estimator:
    """Expectation values of Pauli-sum observables.

    shots=None gives exact values from the statevector. With shots, each
    qubit-wise commuting group is measured after a basis rotation and the
    standard error is propagated from the sample variance.
    """

    def __init__(self, *, seed: int | None = None) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def run(self, circuits: CircuitIR | Sequence[CircuitIR], observables: PauliSum | Sequence[PauliSum],
            parameter_values: Any = None, *, shots: int | None = None) -> EstimatorResult:
        single = isinstance(circuits, CircuitIR)
        circs = [circuits] if single else list(circuits)
        obs = [observables] * len(circs) if isinstance(observables, PauliSum) else list(observables)
        if single and parameter_values is not None:
            parameter_values = [parameter_values]
        vals = parameter_values or [None] * len(circs)
        if not (len(circs) == len(obs) == len(vals)):
            raise ValidationError("circuits, observables and parameter_values must have the same length")
        values, errs = [], []
        for c, o, v in zip(circs, obs, vals):
            if o.n_qubits != c.n_qubits:
                raise ValidationError(f"observable acts on {o.n_qubits} qubits but circuit has {c.n_qubits}")
            c = _bind(c, v)
            psi = StatevectorSimulator().statevector(c)
            if shots is None:
                values.append(o.expectation(psi)); errs.append(0.0)
            else:
                m, s = self._sampled(psi, o, shots)
                values.append(m); errs.append(s)
        return EstimatorResult(values, errs, shots, "statevector", shots is None)

    def _sampled(self, psi: np.ndarray, obs: PauliSum, shots: int) -> tuple[float, float]:
        from .matrices import H as Hm, S as Sm
        from .simulator import apply_matrix
        n = obs.n_qubits
        mean, var = 0.0, 0.0
        for group in obs.qubitwise_commuting_groups():
            basis = ["I"] * n
            for lab in group:
                for k, ch in enumerate(lab):
                    if ch != "I":
                        basis[k] = ch
            phi = psi.copy()
            for k, ch in enumerate(basis):
                q = n - 1 - k
                if ch == "X":
                    phi = apply_matrix(phi, n, Hm, (q,))
                elif ch == "Y":
                    phi = apply_matrix(phi, n, Hm @ Sm.conj().T, (q,))
            p = np.abs(phi) ** 2
            p /= p.sum()
            samples = self.rng.choice(len(p), size=shots, p=p)
            vals = np.zeros(shots)
            for lab in group:
                coeff = obs.terms[lab]
                mask = 0
                for k, ch in enumerate(lab):
                    if ch != "I":
                        mask |= 1 << (n - 1 - k)
                if mask == 0:
                    vals += coeff
                    continue
                par = np.array([bin(int(s) & mask).count("1") & 1 for s in samples])
                vals += coeff * np.where(par, -1.0, 1.0)
            mean += float(vals.mean())
            var += float(vals.var(ddof=1)) / shots if shots > 1 else 0.0
        return mean, math.sqrt(var)


def expectation(circuit: CircuitIR, observable: PauliSum, values: Any = None) -> float:
    """Exact expectation value <psi(values)|O|psi(values)>."""
    return Estimator().run(circuit, observable, values).values[0]
