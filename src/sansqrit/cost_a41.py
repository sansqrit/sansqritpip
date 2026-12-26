"""A cost model for the compiler (roadmap AR-218): what a circuit costs on a device, fitted to measurements, used to choose.

    model = CostModel(two_qubit_error=0.01, idle_rate=2e3)          # or CostModel.from_profile(profile), or fit_cost_model(samples)
    model.estimate(circuit)["predicted_success"]
    choose_circuit(source, {"a": first, "b": second}, model)        # only candidates equal to the source are ranked
    optimize_for(circuit, model)                                    # equality saturation with the model's gate costs

The model is the common "estimated success probability": the product of (1 - gate error) over all gates, times a decay for the
time that qubits wait (Nishio et al., arXiv 1903.10963). It is a model: it knows no crosstalk, no coherent errors and no
differences between states. ``fit_cost_model`` finds its numbers from circuits whose success was measured.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

import numpy as np
from scipy.optimize import nnls
from scipy.stats import spearmanr

from .egraph_a41 import circuit_metrics, saturate_optimize
from .errors import ResourceLimitExceeded, UnboundParameterError, ValidationError, VerificationError
from .interop import as_ir
from .quantum.circuit_ir import CircuitIR

__all__ = ["CostModel", "choose_circuit", "evaluate_cost_model", "fit_cost_model", "optimize_for"]


@dataclass(frozen=True)
class CostModel:
    """``gate_errors`` and ``durations`` may name single gates; other gates take the value for their number of qubits.

    ``idle_rate`` is the decay per second of one waiting qubit."""

    one_qubit_error: float = 1e-4
    two_qubit_error: float = 1e-2
    measure_error: float = 0.0
    one_qubit_seconds: float = 5e-8
    two_qubit_seconds: float = 3e-7
    idle_rate: float = 0.0
    gate_errors: Mapping[str, float] = field(default_factory=dict)
    durations: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for e in (self.one_qubit_error, self.two_qubit_error, self.measure_error, *self.gate_errors.values()):
            if not 0 <= e < 1:
                raise ValidationError("a gate error is a probability below 1")
        for s in (self.one_qubit_seconds, self.two_qubit_seconds, self.idle_rate, *self.durations.values()):
            if not (s >= 0 and math.isfinite(s)):
                raise ValidationError("durations and rates are finite and not negative")

    @classmethod
    def from_profile(cls, profile) -> "CostModel":
        """From a ``DeviceProfile``: its gate errors and durations, and the mean of (1/T1 + 1/T2)/2 as the idle rate."""
        rates = [(1 / t1 + 1 / t2) / 2 for t1, t2 in zip(profile.t1_seconds, profile.t2_seconds) if t1 > 0 and t2 > 0]
        return cls(gate_errors=dict(profile.gate_errors), durations=dict(profile.durations_seconds), idle_rate=float(np.mean(rates)) if rates else 0.0)

    def error(self, name: str, qubits) -> float:
        if name == "barrier":
            return 0.0
        if name in self.gate_errors:
            return self.gate_errors[name]
        if name == "measure":
            return self.measure_error
        if len(qubits) > 2:
            raise ValidationError(f"give an error for {name}, or translate it into gates on two qubits first")
        return self.one_qubit_error if len(qubits) == 1 else self.two_qubit_error

    def seconds(self, name: str, qubits) -> float:
        if name == "barrier":
            return 0.0
        return self.durations.get(name, self.one_qubit_seconds if len(qubits) == 1 else self.two_qubit_seconds)

    def gate_cost(self, name: str, qubits) -> float:
        """What one gate adds to -log(success). Always positive, as the search needs."""
        return -math.log1p(-self.error(name, qubits)) + self.idle_rate * self.seconds(name, qubits) * 1e-3 + 1e-9

    def estimate(self, circuit) -> dict[str, float]:
        """Counts, duration of the schedule that starts every gate as early as possible, waiting time and predicted success."""
        c = as_ir(circuit)
        ready = [0.0] * c.n_qubits
        used = [False] * c.n_qubits
        idle, log_success = 0.0, 0.0
        for i in c:
            start = max((ready[q] for q in i.qubits), default=0.0)
            for q in i.qubits:
                if used[q]:
                    idle += start - ready[q]
                used[q] = i.name != "barrier" or used[q]
                ready[q] = start + self.seconds(i.name, i.qubits)
            log_success += math.log1p(-self.error(i.name, i.qubits))
        return {**circuit_metrics(c), "duration_seconds": max(ready, default=0.0), "idle_seconds": idle,
                "predicted_success": math.exp(log_success - self.idle_rate * idle)}


def _samples(samples) -> list[tuple[CircuitIR, float]]:
    out = []
    for circuit, success in samples:
        if not 0 < success <= 1:
            raise ValidationError("a measured success is above 0 and at most 1")
        out.append((as_ir(circuit), float(success)))
    return out


def fit_cost_model(samples, *, base: CostModel | None = None) -> CostModel:
    """One-qubit error, two-qubit error and idle rate that fit ``[(circuit, measured success), ...]`` best (least squares on logs)."""
    samples = _samples(samples)
    base = base or CostModel()
    rows, target = [], []
    for c, success in samples:
        one = sum(i.is_gate and len(i.qubits) == 1 for i in c)
        two = sum(i.is_gate and len(i.qubits) == 2 for i in c)
        if one + two != sum(i.is_gate for i in c):
            raise ValidationError("translate gates on three or more qubits before fitting")
        rows.append([one, two, base.estimate(c)["idle_seconds"]])
        target.append(-math.log(success))
    matrix = np.array(rows, dtype=float)
    if len(rows) < 3:
        raise ValidationError("at least 3 measured circuits are needed")
    used = [k for k in range(3) if matrix[:, k].any()]
    scale = np.abs(matrix[:, used]).max(axis=0) if used else np.array([])
    if not used or np.linalg.matrix_rank(matrix[:, used] / scale) < len(used):
        raise ValidationError("these circuits cannot tell the three errors apart; vary the numbers of gates")
    solution, _ = nnls(matrix[:, used] / scale, np.array(target))
    value = [0.0, 0.0, 0.0]
    for k, x, s in zip(used, solution, scale):
        value[k] = float(x / s)
    return replace(base, one_qubit_error=-math.expm1(-value[0]), two_qubit_error=-math.expm1(-value[1]), idle_rate=value[2], gate_errors={})


def evaluate_cost_model(model: CostModel, samples) -> dict[str, float]:
    """How well the model predicts circuits it has not seen, next to plain gate counting."""
    samples = _samples(samples)
    if len(samples) < 3:
        raise ValidationError("at least 3 measured circuits are needed")
    measured = np.array([s for _, s in samples])
    predicted = np.array([model.estimate(c)["predicted_success"] for c, _ in samples])
    counts = np.array([-circuit_metrics(c)["gates"] for c, _ in samples])
    return {"circuits": len(samples), "rms_error": float(np.sqrt(np.mean((predicted - measured) ** 2))),
            "rank_correlation": float(spearmanr(predicted, measured).statistic), "gate_count_rank_correlation": float(spearmanr(counts, measured).statistic)}


def _same_up_to_phase(a: CircuitIR, b: CircuitIR) -> bool:
    u, v = a.unitary_matrix(), b.unitary_matrix()
    k = np.unravel_index(np.argmax(np.abs(u)), u.shape)
    return abs(abs(v[k]) - abs(u[k])) < 1e-8 and bool(np.abs(v * (u[k] / v[k]) - u).max() < 1e-8)


def choose_circuit(source, candidates: Mapping[str, Any], model: CostModel) -> dict[str, Any]:
    """Rank the candidates by predicted success. Every candidate is first compared with the source as a matrix (up to 10 qubits)."""
    started = time.perf_counter()
    a = as_ir(source)
    if not candidates:
        raise ValidationError("give at least one candidate")
    if a.n_qubits > 10:
        raise ResourceLimitExceeded("candidates are compared as matrices, on at most 10 qubits")
    table = {}
    for name, circuit in candidates.items():
        b = as_ir(circuit)
        if not (a.is_bound() and b.is_bound()):
            raise UnboundParameterError("give every parameter a value first")
        if not all(i.is_gate or i.name == "barrier" for c in (a, b) for i in c) or any(i.condition is not None for c in (a, b) for i in c):
            raise ValidationError("only circuits of gates without conditions can be compared")
        if b.n_qubits != a.n_qubits or not _same_up_to_phase(a, b):
            raise VerificationError(f"the candidate {name!r} is not the same operator as the source")
        table[name] = model.estimate(b)
    best = max(table, key=lambda n: (table[n]["predicted_success"], -table[n]["gates"]))
    before = model.estimate(a)
    return {"best": best, "circuit": as_ir(candidates[best]), "source": before, "candidates": table,
            "change": {k: table[best][k] - before[k] for k in before}, "seconds": time.perf_counter() - started}


def optimize_for(circuit, model: CostModel, **limits) -> dict[str, Any]:
    """Equality saturation that pays the model's gate costs. Keeps the source when the model predicts the rewrite to be worse."""
    source = as_ir(circuit)
    found = saturate_optimize(source, cost=model.gate_cost, **limits)
    before, after = model.estimate(source), model.estimate(found.circuit)
    kept = after["predicted_success"] >= before["predicted_success"]
    after = after if kept else before
    return {"circuit": found.circuit if kept else source, "rewritten": kept, "before": before, "after": after,
            "change": {k: after[k] - before[k] for k in before}, "compile_seconds": found.report["seconds"], "max_difference": found.report["max_difference"]}
