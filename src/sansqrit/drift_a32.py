"""Devices that drift: a value wanders after its calibration, and results get worse with time.

The wandering value x (a frequency offset in radians per second, or an angle error in radians) is an Ornstein-Uhlenbeck process with
standard deviation ``sigma`` and memory ``tau`` seconds. It is drawn exactly at the given times, so there is no error from a time step.

    ramsey_decay(sigma, tau, times)                 # loss of phase of an idle qubit, simulated and by formula
    pulse_error_after(sigma, tau, gates, delays)    # error of repeated X gates some time after a calibration
    recalibrate_after(sigma, tau, gates, limit)     # when to calibrate again
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError


def _check(sigma: float, tau: float, times: Sequence[float], samples: int) -> np.ndarray:
    t = np.asarray(times, float)
    if not all(math.isfinite(v) for v in (sigma, tau)) or sigma < 0 or tau <= 0 or t.ndim != 1 or not len(t) or not np.isfinite(t).all() or (t < 0).any() or (np.diff(t) <= 0).any():
        raise ValidationError("sigma from 0, tau above 0, and rising times from 0 are needed")
    if type(samples) is not int or not 2 <= samples <= 1_000_000 or samples * len(t) > 20_000_000:
        raise ResourceLimitExceeded("give 2 to 1,000,000 samples, and at most 20 million values in total")
    return t


def drift_paths(sigma: float, tau: float, times: Sequence[float], *, samples: int = 1000, start: float | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Values of x and its integral from time 0, both as arrays (samples, times). ``start`` is the value at time 0; None draws it from the steady state."""
    t = _check(sigma, tau, times, samples)
    rng = np.random.default_rng(seed)
    x = rng.normal(0, sigma, samples) if start is None else np.full(samples, float(start))
    area, xs, areas, before = np.zeros(samples), np.empty((samples, len(t))), np.empty((samples, len(t))), 0.0
    for k, now in enumerate(t):
        r = (now - before) / tau
        lost = -math.expm1(-r)  # 1 - exp(-r)
        # joint normal distribution of the change of x and of its integral over the step
        vx = sigma ** 2 * -math.expm1(-2 * r)
        va = sigma ** 2 * tau ** 2 * (2 * r - 2 * lost - lost ** 2) if r > 1e-3 else sigma ** 2 * tau ** 2 * (2 / 3 * r ** 3 - r ** 4 / 2)
        cov = sigma ** 2 * tau * lost ** 2
        a, b = rng.normal(size=(2, samples))
        dx = math.sqrt(vx) * a
        slope = cov / vx if vx else 0.0
        area = area + x * tau * lost + slope * dx + math.sqrt(max(0.0, va - slope * cov)) * b
        x = x * (1 - lost) + dx
        xs[:, k], areas[:, k], before = x, area, now
    return xs, areas


def ramsey_decay(sigma: float, tau: float, times: Sequence[float], *, samples: int = 20_000, seed: int = 0) -> dict[str, Any]:
    """A qubit in (|0> + |1>)/sqrt(2) idles while its frequency drifts. ``coherence`` is twice the size of the off-diagonal element.

    The formula is exp(-sigma² tau² (t/tau - 1 + exp(-t/tau))). ``density`` holds the averaged states.
    """
    t = _check(sigma, tau, times, samples)
    _, phase = drift_paths(sigma, tau, t, samples=samples, seed=seed)
    mean = np.exp(1j * phase).mean(0)
    rho = np.empty((len(t), 2, 2), complex)
    rho[:, 0, 0] = rho[:, 1, 1] = 0.5
    rho[:, 0, 1], rho[:, 1, 0] = mean.conj() / 2, mean / 2
    r = t / tau
    small = r < 1e-4
    growth = np.where(small, r ** 2 / 2 - r ** 3 / 6, r + np.expm1(-r))
    return {"times": t.tolist(), "coherence": mean.real.tolist(), "error": (np.cos(phase).std(0, ddof=1) / math.sqrt(samples)).tolist(), "formula": np.exp(-(sigma * tau) ** 2 * growth).tolist(), "density": rho, "samples": samples}


def _spread(sigma: float, tau: float, delay: np.ndarray) -> np.ndarray:
    return sigma ** 2 * -np.expm1(-2 * delay / tau)


def pulse_error_after(sigma: float, tau: float, gates: int, delays: Sequence[float], *, samples: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Chance of a wrong result after ``gates`` X gates whose angle error has wandered since a calibration at time 0.

    Every sample moves its own state vector gate by gate. The formula is (1 - exp(-gates² s²/2))/2 with s² = sigma² (1 - exp(-2 delay/tau)).
    The error is taken as fixed during one circuit, which is much shorter than ``tau``.
    """
    from .quantum.circuit_ir import CircuitIR
    from .quantum.simulator import instruction_matrix
    if type(gates) is not int or not 1 <= gates <= 1000:
        raise ValidationError("give 1 to 1000 gates")
    t = _check(sigma, tau, delays, samples)
    if samples * len(t) * gates > 5_000_000:
        raise ResourceLimitExceeded("at most 5 million gates are simulated")
    x, _ = drift_paths(sigma, tau, t, samples=samples, start=0.0, seed=seed)
    state = np.zeros((2, *x.shape), complex)
    state[0] = 1
    half = (math.pi + x) / 2
    probe = instruction_matrix(CircuitIR(1).rx(float(2 * half.flat[0]), 0).instructions[0])
    u = np.array([[np.cos(half), -1j * np.sin(half)], [-1j * np.sin(half), np.cos(half)]])
    if not np.allclose(u[:, :, 0, 0], probe, atol=1e-12):
        raise ValidationError("the rotation differs from the one of the simulator")
    for _ in range(gates):
        state = np.einsum("ab...,b...->a...", u, state)
    wrong = np.abs(state[1 - gates % 2]) ** 2
    s2 = _spread(sigma, tau, t)
    return {"delays": t.tolist(), "wrong": wrong.mean(0).tolist(), "error": (wrong.std(0, ddof=1) / math.sqrt(samples)).tolist(), "formula": (-np.expm1(-gates ** 2 * s2 / 2) / 2).tolist(), "samples": samples,
            "norm": float(np.abs((np.abs(state) ** 2).sum(0) - 1).max())}


def recalibrate_after(sigma: float, tau: float, gates: int, limit: float) -> float:
    """Seconds after a calibration until the average chance of a wrong result reaches ``limit``; infinity if it never does."""
    _check(sigma, tau, [0.0], 2)
    if type(gates) is not int or gates < 1 or not 0 < limit < 0.5:
        raise ValidationError("give at least one gate and a limit between 0 and 0.5")
    need = -2 * math.log1p(-2 * limit) / gates ** 2  # the variance at which the formula gives the limit
    share = need / sigma ** 2 if sigma else math.inf
    return math.inf if share >= 1 else -tau / 2 * math.log1p(-share)


__all__ = ["drift_paths", "ramsey_decay", "pulse_error_after", "recalibrate_after"]
