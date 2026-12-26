"""Gradients of expectation values (register V2-022, V2-023, QML-018, QML-020, CMP-140).

``parameter_shift_gradient`` applies the two-term shift rule per gate occurrence
and the chain rule for compound expressions (``2*theta + pi/4``) and shared
parameters. Gates without a valid two-term rule fall back to central finite
differences only if ``method='auto'``; the method actually used is reported.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from ..errors import ValidationError
from .circuit_ir import CircuitIR, Instruction
from .matrices import SHIFT_RULE_GATES
from .observables import PauliSum
from .parameters import Parameter, ParameterExpression
from .simulator import StatevectorSimulator


@dataclass
class GradientResult:
    gradient: np.ndarray
    parameters: list[Parameter]
    method: str
    evaluations: int


def _values_map(circuit: CircuitIR, values: Mapping | Sequence[float]) -> dict[Parameter, float]:
    params = circuit.parameters
    if isinstance(values, Mapping):
        by_name = {p.name: p for p in params}
        return {(by_name[k] if isinstance(k, str) else k): float(v) for k, v in values.items()}
    vals = list(values)
    if len(vals) != len(params):
        raise ValidationError(f"expected {len(params)} parameter values, got {len(vals)}")
    return dict(zip(params, vals))


def _energy_with_instr(circuit: CircuitIR, observable: PauliSum, numeric: list[Instruction]) -> float:
    c = CircuitIR(circuit.n_qubits, circuit.n_clbits, numeric, circuit.name, global_phase=circuit.global_phase)
    return observable.expectation(StatevectorSimulator().statevector(c))


def parameter_shift_gradient(circuit: CircuitIR, observable: PauliSum, values: Mapping | Sequence[float], *,
                             method: str = "auto") -> GradientResult:
    """d<O>/d(theta) for every free parameter, in ``circuit.parameters`` order."""
    if method not in {"auto", "parameter_shift"}:
        raise ValidationError("method must be 'auto' or 'parameter_shift'")
    params = circuit.parameters
    vmap = _values_map(circuit, values)
    # numeric copy of all instructions
    base: list[Instruction] = []
    for ins in circuit.instructions:
        ps = tuple(p.evaluate(vmap) if isinstance(p, ParameterExpression) else p for p in ins.params)
        base.append(Instruction(ins.name, ins.qubits, ps, ins.clbits, ins.condition, ins.matrix, ins.label))
    grad = np.zeros(len(params))
    evals = 0
    used_fd = False
    for k, ins in enumerate(circuit.instructions):
        for j, p in enumerate(ins.params):
            if not isinstance(p, ParameterExpression) or not p.parameters:
                continue
            if ins.name in SHIFT_RULE_GATES and len(ins.params) == 1:
                def shifted(delta: float) -> float:
                    tmp = list(base)
                    old = tmp[k]
                    tmp[k] = Instruction(old.name, old.qubits, (old.params[0] + delta,), old.clbits, old.condition)
                    return _energy_with_instr(circuit, observable, tmp)
                d_angle = 0.5 * (shifted(math.pi / 2) - shifted(-math.pi / 2))
                evals += 2
            else:
                if method == "parameter_shift":
                    raise ValidationError(f"gate {ins.name} has no two-term shift rule; use method='auto'")
                used_fd = True
                h = 1e-6

                def shifted_fd(delta: float) -> float:
                    tmp = list(base)
                    old = tmp[k]
                    ps = list(old.params)
                    ps[j] += delta
                    tmp[k] = Instruction(old.name, old.qubits, tuple(ps), old.clbits, old.condition)
                    return _energy_with_instr(circuit, observable, tmp)
                d_angle = (shifted_fd(h) - shifted_fd(-h)) / (2 * h)
                evals += 2
            for i, prm in enumerate(params):
                if prm in p.parameters:
                    grad[i] += d_angle * p.diff(prm).evaluate(vmap)
    return GradientResult(grad, params, "parameter_shift+finite_difference" if used_fd else "parameter_shift", evals)


def finite_difference_gradient(circuit: CircuitIR, observable: PauliSum, values: Mapping | Sequence[float], *,
                               step: float = 1e-6) -> GradientResult:
    params = circuit.parameters
    vmap = _values_map(circuit, values)
    x0 = np.array([vmap[p] for p in params])
    grad = np.zeros(len(params))

    def f(x: np.ndarray) -> float:
        return observable.expectation(circuit.bind(dict(zip(params, x))).statevector())

    for i in range(len(params)):
        e = np.zeros(len(params)); e[i] = step
        grad[i] = (f(x0 + e) - f(x0 - e)) / (2 * step)
    return GradientResult(grad, params, "finite_difference", 2 * len(params))


def spsa_gradient(circuit: CircuitIR, observable: PauliSum, values: Mapping | Sequence[float], *,
                  c: float = 0.1, samples: int = 1, seed: int | None = None) -> GradientResult:
    """Simultaneous perturbation estimate (2 evaluations per sample regardless of parameter count)."""
    rng = np.random.default_rng(seed)
    params = circuit.parameters
    vmap = _values_map(circuit, values)
    x0 = np.array([vmap[p] for p in params])

    def f(x: np.ndarray) -> float:
        return observable.expectation(circuit.bind(dict(zip(params, x))).statevector())

    g = np.zeros(len(params))
    for _ in range(samples):
        delta = rng.choice([-1.0, 1.0], size=len(params))
        g += (f(x0 + c * delta) - f(x0 - c * delta)) / (2 * c) * delta
    return GradientResult(g / samples, params, "spsa", 2 * samples)
