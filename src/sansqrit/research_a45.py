"""Small experiments, each with a classical baseline, its assumptions and its resource cost (AR-302).

    list_experiments()
    run_experiment("grover", bits=8, seed=1)     # {"result", "baseline", "assumptions", "resources"}

They are ideal simulations on a laptop, for learning and for trying ideas. None of them is evidence of an advantage.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from .errors import UnknownFunctionError, ValidationError

__all__ = ["list_experiments", "run_experiment"]


def _whole(value, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValidationError(f"{name} is a whole number from {low} to {high}")
    return value


def _grover(seed: int, bits: int = 8, shots: int = 200):
    bits, shots = _whole(bits, "bits", 2, 20), _whole(shots, "shots", 1, 100_000)
    rng = np.random.default_rng(seed)
    size = 1 << bits
    marked = int(rng.integers(size))
    rounds = int(math.floor(math.pi / 4 * math.sqrt(size)))
    state = np.full(size, 1 / math.sqrt(size))
    for _ in range(rounds):
        state[marked] *= -1
        state = 2 * state.mean() - state
    probability = float(state[marked] ** 2)
    found = int((rng.choice(size, size=shots, p=state**2 / np.sum(state**2)) == marked).sum())
    order = rng.permutation(size)
    looked = int(np.nonzero(order == marked)[0][0]) + 1
    return ({"marked": marked, "success_probability": probability, "hits": found, "shots": shots},
            {"method": "look at entries one by one in random order", "queries_this_run": looked, "expected_queries": (size + 1) / 2},
            "a noiseless device and an oracle that costs one call; building the oracle and loading data are not counted",
            {"qubits": bits, "oracle_calls_per_shot": rounds, "amplitudes_simulated": size})


def _phase_estimation(seed: int, bits: int = 6):
    bits = _whole(bits, "bits", 1, 14)
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    unitary = q * (np.diag(r) / np.abs(np.diag(r)))
    values, vectors = np.linalg.eig(unitary)
    true = float(np.angle(values[0]) / (2 * math.pi)) % 1.0
    size = 1 << bits
    amplitudes = np.exp(2j * math.pi * np.arange(size) * true) / math.sqrt(size)  # the counting register after the controlled powers
    probabilities = np.abs(np.fft.fft(amplitudes) / math.sqrt(size)) ** 2
    best = int(np.argmax(probabilities))
    error = min(abs(best / size - true), 1 - abs(best / size - true))
    return ({"phase": best / size, "error": error, "probability": float(probabilities[best]), "error_bound": 1 / (2 * size)},
            {"method": "numpy.linalg.eig on the 2 by 2 matrix", "phase": true},
            "the eigenvector is prepared exactly and controlled powers of the unitary are given",
            {"qubits": bits + 1, "controlled_unitary_uses": size - 1})


def _quantum_walk(seed: int, steps: int = 60):
    steps = _whole(steps, "steps", 1, 2000)
    size = 2 * steps + 1
    state = np.zeros((2, size), dtype=complex)
    state[0, steps], state[1, steps] = 1 / math.sqrt(2), 1j / math.sqrt(2)
    hadamard = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    for _ in range(steps):
        state = hadamard @ state
        state[0], state[1] = np.roll(state[0], -1), np.roll(state[1], 1)
    p = np.sum(np.abs(state) ** 2, axis=0)
    x = np.arange(-steps, steps + 1)
    spread = float(math.sqrt(np.sum(p * x**2) - np.sum(p * x) ** 2))
    rng = np.random.default_rng(seed)
    walkers = rng.binomial(steps, 0.5, size=20_000) * 2 - steps
    return ({"spread": spread, "spread_per_step": spread / steps},
            {"method": "20,000 simulated coin-flip walks", "spread": float(walkers.std()), "theory": math.sqrt(steps)},
            "a walk on a line with a Hadamard coin and no noise; a wider spread alone solves no problem",
            {"qubits": 1 + math.ceil(math.log2(size)), "steps": steps})


def _swap_test(seed: int, qubits: int = 3, shots: int = 4000):
    qubits, shots = _whole(qubits, "qubits", 1, 10), _whole(shots, "shots", 1, 10_000_000)
    rng = np.random.default_rng(seed)
    a, b = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 1 << qubits)) + 1j * rng.normal(size=(2, 1 << qubits)))
    exact = float(abs(np.vdot(a, b)) ** 2)
    zero = rng.binomial(shots, (1 + exact) / 2) / shots
    estimate = max(0.0, 2 * zero - 1)
    return ({"overlap": estimate, "standard_error": 2 * math.sqrt(zero * (1 - zero) / shots), "error": abs(estimate - exact)},
            {"method": "inner product of the two stored vectors", "overlap": exact},
            "both states can be prepared as often as needed; preparation is not counted and readout is perfect",
            {"qubits": 2 * qubits + 1, "shots": shots, "controlled_swaps_per_shot": qubits})


_EXPERIMENTS: dict[str, tuple[str, Callable]] = {
    "grover": ("unstructured search against looking one by one", _grover),
    "phase_estimation": ("eigenphase of a unitary against numpy", _phase_estimation),
    "quantum_walk": ("spread of a quantum walk against a random walk", _quantum_walk),
    "swap_test": ("overlap of two states from shots against the exact value", _swap_test),
}


def list_experiments() -> dict[str, str]:
    return {name: text for name, (text, _) in _EXPERIMENTS.items()}


def run_experiment(name: str, *, seed: int = 0, **settings: Any) -> dict[str, Any]:
    if name not in _EXPERIMENTS:
        raise UnknownFunctionError(f"no experiment {name!r}; there are {', '.join(_EXPERIMENTS)}")
    _whole(seed, "seed", 0, 2**63)
    try:
        result, baseline, assumptions, resources = _EXPERIMENTS[name][1](seed, **settings)
    except TypeError:
        raise ValidationError(f"{name} does not take these settings") from None
    return {"experiment": name, "seed": seed, "result": result, "baseline": baseline, "assumptions": assumptions, "resources": resources}
