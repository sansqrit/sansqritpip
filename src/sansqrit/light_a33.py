"""Light instead of qubits: modes with squeezing, displacement, beam splitters, loss and measurements.

Two calculations of the same program that share no code: ``GaussianState`` (mean and covariance; exact, any brightness, up to 200 modes)
and ``fock_state`` (amplitudes per photon number up to a cutoff; also for gates that are not Gaussian). ``cutoff_study`` compares them.

Conventions: x = (a + a†)/sqrt(2), p = (a - a†)/(i sqrt(2)), so the vacuum has variance 1/2. All x come before all p.
Modes are not qubits: a mode has unlimited levels, and results are reported per mode and photon number.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np
from scipy.linalg import expm

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError

#: gate: (number of modes, parameters, is it Gaussian)
GATES: dict[str, tuple[int, tuple[str, ...], bool]] = {
    "squeeze": (1, ("r", "phi"), True), "displace": (1, ("re", "im"), True), "rotate": (1, ("phi",), True), "beamsplitter": (2, ("theta", "phi"), True), "loss": (1, ("eta",), True),
    "kerr": (1, ("kappa",), False), "cubic": (1, ("gamma",), False)}


@dataclass
class LightCircuit:
    """A program on modes. ``add("squeeze", [0], 0.5, 0)`` or the short forms ``squeeze(0, 0.5)`` and so on."""

    modes: int
    gates: list[tuple[str, tuple[int, ...], tuple[float, ...]]] = field(default_factory=list)

    def __post_init__(self):
        if type(self.modes) is not int or not 1 <= self.modes <= 200:
            raise ValidationError("a light circuit has 1 to 200 modes")
        given, self.gates = self.gates, []
        for name, modes, values in given:
            self.add(name, modes, *values)

    def add(self, name: str, modes: Sequence[int], *values: float) -> "LightCircuit":
        if name not in GATES:
            raise ValidationError(f"unknown gate {name!r}; known are {', '.join(GATES)}")
        size, names, _ = GATES[name]
        modes = tuple(modes)
        if len(modes) != size or len(set(modes)) != size or any(type(m) is not int or not 0 <= m < self.modes for m in modes):
            raise ValidationError(f"{name} needs {size} different modes from 0 to {self.modes - 1}")
        if len(values) != len(names) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValidationError(f"{name} needs the numbers {', '.join(names)}")
        if name == "loss" and not 0 <= values[0] <= 1:
            raise ValidationError("eta is the part of the light that passes, from 0 to 1")
        self.gates.append((name, modes, tuple(float(v) for v in values)))
        return self

    def squeeze(self, mode: int, r: float, phi: float = 0.0):
        return self.add("squeeze", [mode], r, phi)

    def displace(self, mode: int, alpha: complex):
        return self.add("displace", [mode], complex(alpha).real, complex(alpha).imag)

    def rotate(self, mode: int, phi: float):
        return self.add("rotate", [mode], phi)

    def beamsplitter(self, a: int, b: int, theta: float = math.pi / 4, phi: float = 0.0):
        return self.add("beamsplitter", [a, b], theta, phi)

    def loss(self, mode: int, eta: float):
        return self.add("loss", [mode], eta)

    def kerr(self, mode: int, kappa: float):
        return self.add("kerr", [mode], kappa)

    def cubic(self, mode: int, gamma: float):
        return self.add("cubic", [mode], gamma)

    @property
    def gaussian(self) -> bool:
        return all(GATES[g[0]][2] for g in self.gates)

    def to_json(self) -> str:
        return json.dumps({"schema": "sansqrit.light/1", "modes": self.modes, "gates": [[n, list(m), list(v)] for n, m, v in self.gates]})

    @classmethod
    def from_json(cls, text: str) -> "LightCircuit":
        try:
            d = json.loads(text)
            if set(d) != {"schema", "modes", "gates"} or d["schema"] != "sansqrit.light/1":
                raise ValueError
            return cls(d["modes"], [(n, tuple(m), tuple(v)) for n, m, v in d["gates"]])
        except (ValueError, TypeError, KeyError) as exc:
            raise ValidationError("this is not a light circuit") from exc


@dataclass(frozen=True)
class LightDevice:
    """What a photonic chip can do: gates, neighbours for beam splitters, largest squeezing, light that passes each gate."""

    name: str
    modes: int
    gates: tuple[str, ...] = ("squeeze", "displace", "rotate", "beamsplitter")
    links: tuple[tuple[int, int], ...] | None = None
    max_squeezing: float = 1.0
    max_displacement: float = 3.0
    transmission: float = 1.0

    def problems(self, circuit: LightCircuit) -> list[str]:
        """Every reason why the circuit cannot run here. An empty list means it can."""
        out = [f"{circuit.modes} modes are needed, the device has {self.modes}"] if circuit.modes > self.modes else []
        for k, (name, modes, v) in enumerate(circuit.gates):
            if name not in self.gates:
                out.append(f"gate {k}: the device has no {name}")
            elif name == "beamsplitter" and self.links is not None and not {modes, modes[::-1]} & set(self.links):
                out.append(f"gate {k}: modes {modes[0]} and {modes[1]} are not neighbours")
            elif name == "squeeze" and abs(v[0]) > self.max_squeezing or name == "displace" and math.hypot(*v) > self.max_displacement:
                out.append(f"gate {k}: {name} is stronger than the device allows")
        return out

    def with_loss(self, circuit: LightCircuit) -> LightCircuit:
        """The circuit as this device runs it: after every gate each of its modes loses light. Refuses what the device cannot do."""
        if found := self.problems(circuit):
            raise FeatureNotAvailableError("; ".join(found[:5]))
        out = LightCircuit(circuit.modes)
        for name, modes, v in circuit.gates:
            out.add(name, modes, *v)
            for m in modes:
                if self.transmission < 1:
                    out.loss(m, self.transmission)
        return out


# ------------------------------------------------------------------ mean and covariance
class GaussianState:
    """Exact state of Gaussian gates. Starts dark."""

    def __init__(self, modes: int):
        self.modes = modes
        self.mean, self.cov = np.zeros(2 * modes), np.eye(2 * modes) / 2

    @classmethod
    def of(cls, circuit: LightCircuit) -> "GaussianState":
        s = cls(circuit.modes)
        for name, modes, v in circuit.gates:
            if not GATES[name][2]:
                raise FeatureNotAvailableError(f"{name} is not Gaussian; use fock_state")
            s._apply(name, modes, v)
        return s

    def _apply(self, name, modes, v) -> None:
        n, at = self.modes, [*modes, *(m + self.modes for m in modes)]
        if name == "displace":
            self.mean[at] += math.sqrt(2) * np.array(v)
            return
        if name == "loss":
            keep = np.ones(2 * n)
            keep[at] = math.sqrt(v[0])
            self.mean, self.cov = keep * self.mean, keep[:, None] * self.cov * keep
            self.cov[at, at] += (1 - v[0]) / 2
            return
        # a -> U a + W a†, written for x and p
        if name == "squeeze":
            u, w = np.array([[math.cosh(v[0])]], complex), np.array([[-np.exp(1j * v[1]) * math.sinh(v[0])]])
        elif name == "rotate":
            u, w = np.array([[np.exp(1j * v[0])]]), np.zeros((1, 1), complex)
        else:
            c, s = math.cos(v[0]), np.exp(1j * v[1]) * math.sin(v[0])
            u, w = np.array([[c, -np.conj(s)], [s, c]]), np.zeros((2, 2), complex)
        block = np.block([[(u + w).real, (w - u).imag], [(u + w).imag, (u - w).real]])
        self.mean[at] = block @ self.mean[at]
        self.cov[at] = block @ self.cov[at]
        self.cov[:, at] = self.cov[:, at] @ block.T

    def photons(self) -> np.ndarray:
        """Average number of photons in every mode."""
        n = self.modes
        d = np.diag(self.cov) + self.mean**2
        return (d[:n] + d[n:] - 1) / 2

    def smallest_symplectic(self) -> float:
        """At least 1/2 for every state that exists; 1/2 in every direction for a pure one."""
        n = self.modes
        omega = np.block([[np.zeros((n, n)), np.eye(n)], [-np.eye(n), np.zeros((n, n))]])
        return float(np.abs(np.linalg.eigvals(1j * omega @ self.cov)).min())

    def quadrature(self, mode: int, angle: float = 0.0) -> tuple[float, float]:
        """Mean and variance of x cos(angle) + p sin(angle)."""
        u = np.zeros(2 * self.modes)
        u[mode], u[mode + self.modes] = math.cos(angle), math.sin(angle)
        return float(u @ self.mean), float(u @ self.cov @ u)

    def homodyne(self, mode: int, angle: float = 0.0, *, seed: int | np.random.Generator = 0, outcome: float | None = None) -> tuple[float, "GaussianState"]:
        """Measure one quadrature. Returns the outcome and the state of the other modes; the measured mode is dark afterwards."""
        rng = np.random.default_rng(seed)
        n = self.modes
        u = np.zeros(2 * n)
        u[mode], u[mode + n] = math.cos(angle), math.sin(angle)
        mean, var = self.quadrature(mode, angle)
        value = float(rng.normal(mean, math.sqrt(var))) if outcome is None else float(outcome)
        c = self.cov @ u
        left = GaussianState(n)
        left.mean, left.cov = self.mean + c * (value - mean) / var, self.cov - np.outer(c, c) / var
        for k in (mode, mode + n):
            left.mean[k] = 0
            left.cov[k, :] = left.cov[:, k] = 0
            left.cov[k, k] = 0.5
        return value, left

    def number_probability(self, pattern: Sequence[int]) -> float:
        """Probability of exactly this many photons per mode, from a loop hafnian. The cost doubles with every photon."""
        n, pattern = self.modes, tuple(pattern)
        if len(pattern) != n or any(type(k) is not int or k < 0 for k in pattern):
            raise ValidationError("give one photon number for each mode")
        if sum(pattern) > 14:
            raise ResourceLimitExceeded("probabilities are calculated for at most 14 photons")
        t = np.block([[np.eye(n), 1j * np.eye(n)], [np.eye(n), -1j * np.eye(n)]]) / math.sqrt(2)
        q = t @ self.cov @ t.conj().T + np.eye(2 * n) / 2
        inverse = np.linalg.inv(q)
        beta = t @ self.mean
        a = np.block([[np.zeros((n, n)), np.eye(n)], [np.eye(n), np.zeros((n, n))]]) @ (np.eye(2 * n) - inverse)
        gamma = beta.conj() @ inverse
        rows = [m for m, k in enumerate(pattern) for _ in range(k)]
        rows += [m + n for m in rows]
        reduced = a[np.ix_(rows, rows)].copy()
        np.fill_diagonal(reduced, gamma[rows])
        front = np.exp(-0.5 * (beta.conj() @ inverse @ beta)).real / math.sqrt(np.linalg.det(q).real)
        return float((front * loop_hafnian(reduced)).real / math.prod(math.factorial(k) for k in pattern))


def loop_hafnian(a: np.ndarray) -> complex:
    """Sum over all ways to pair the indices, where an index may also stay alone with weight a[i, i]."""
    n = len(a)
    if n > 28:
        raise ResourceLimitExceeded("at most 28 indices")
    known = {0: 1.0 + 0j}

    def value(left: int) -> complex:
        if left not in known:
            i = left.bit_length() - 1
            rest = left ^ (1 << i)
            total, others = a[i, i] * value(rest), rest
            while others:
                j = others.bit_length() - 1
                others ^= 1 << j
                if a[i, j] != 0:
                    total += a[i, j] * value(rest ^ (1 << j))
            known[left] = total
        return known[left]
    return complex(value((1 << n) - 1))


def gaussian_boson_sampling(circuit: LightCircuit, *, shots: int = 1000, max_photons: int = 8, seed: int = 0) -> dict[str, Any]:
    """Sample photon patterns of a Gaussian circuit. Patterns above ``max_photons`` are one group; its probability is reported, never hidden."""
    s = GaussianState.of(circuit)
    if circuit.modes > 4 or type(max_photons) is not int or not 1 <= max_photons <= 12:
        raise ResourceLimitExceeded("exact sampling covers up to 4 modes and 12 photons")
    patterns = [p for p in product(range(max_photons + 1), repeat=circuit.modes) if sum(p) <= max_photons]
    chances = np.array([max(s.number_probability(p), 0.0) for p in patterns])
    beyond = max(1 - chances.sum(), 0.0)
    drawn = np.random.default_rng(seed).choice(len(patterns) + 1, size=shots, p=np.append(chances, beyond) / (chances.sum() + beyond))
    counts = Counter("more" if k == len(patterns) else patterns[k] for k in drawn)
    return {"counts": dict(counts), "probabilities": {k: float(v) for k, v in zip(patterns, chances)}, "above_limit": float(beyond), "shots": shots}


# ------------------------------------------------------------------ amplitudes per photon number
def _lower(cutoff: int) -> np.ndarray:
    return np.diag(np.sqrt(np.arange(1, cutoff)), 1)


def _gate(name: str, v: tuple[float, ...], cutoff: int) -> np.ndarray:
    """Matrix of a gate. It is made in a larger space and cut, so that the kept elements are right."""
    big = cutoff + 40 if GATES[name][0] == 1 else cutoff
    a = _lower(big)
    if name == "rotate":
        return np.diag(np.exp(1j * v[0] * np.arange(cutoff)))
    if name == "kerr":
        return np.diag(np.exp(1j * v[0] * np.arange(cutoff) ** 2))
    if name == "squeeze":
        z = v[0] * np.exp(1j * v[1])
        return expm((np.conj(z) * a @ a - z * (a @ a).T) / 2)[:cutoff, :cutoff]
    if name == "displace":
        alpha = complex(*v)
        return expm(alpha * a.T - np.conj(alpha) * a)[:cutoff, :cutoff]
    if name == "cubic":
        values, vectors = np.linalg.eigh((a + a.T) / math.sqrt(2))
        return ((vectors * np.exp(1j * v[0] * values**3 / 3)) @ vectors.T)[:cutoff, :cutoff]
    # a beam splitter keeps the number of photons: one exact block for each total
    u = np.zeros((cutoff,) * 4, complex)
    for total in range(2 * cutoff - 1):
        k = np.arange(total)
        up = np.zeros((total + 1, total + 1), complex)  # up moves one photon from mode b to mode a; index = photons in a
        up[k + 1, k] = np.sqrt((k + 1) * (total - k))
        s = v[0] * np.exp(1j * v[1])
        block = expm(s * up.T - np.conj(s) * up)
        for i in range(total + 1):
            for j in range(total + 1):
                if i < cutoff and total - i < cutoff and j < cutoff and total - j < cutoff:
                    u[i, total - i, j, total - j] = block[i, j]
    return u.reshape(cutoff**2, cutoff**2)


def fock_state(circuit: LightCircuit, cutoff: int, *, start: Mapping[tuple[int, ...], complex] | None = None) -> np.ndarray:
    """Density matrix (with loss) or vector (without) on ``cutoff`` levels per mode; axes are the modes in order.

    Nothing is renormalised: 1 minus the norm is what the cutoff lost."""
    n = circuit.modes
    if type(cutoff) is not int or cutoff < 2:
        raise ValidationError("a cutoff is a whole number from 2")
    mixed = any(g[0] == "loss" for g in circuit.gates)
    if cutoff ** (n * (2 if mixed else 1)) > 1 << 22:
        raise ResourceLimitExceeded("this many modes and levels need more than 4 million numbers")
    state = np.zeros((cutoff,) * n, complex)
    for k, x in (start or {(0,) * n: 1.0}).items():
        state[tuple(k)] = x
    if mixed:
        state = np.multiply.outer(state, state.conj())

    def act(m, modes, side):
        nonlocal state
        axes = [q + side for q in modes]
        m = (m.conj() if side else m).reshape((cutoff,) * (2 * len(modes)))
        state = np.moveaxis(np.tensordot(m, state, (list(range(len(modes), 2 * len(modes))), axes)), range(len(modes)), axes)
    for name, modes, v in circuit.gates:
        if name != "loss":
            m = _gate(name, v, cutoff)
            act(m, modes, 0)
            if mixed:
                act(m, modes, n)
            continue
        before, total = state, 0
        for k in loss_kraus(v[0], cutoff):
            state = before
            act(k, modes, 0)
            act(k, modes, n)
            total = total + state
        state = total
    return state


def loss_kraus(eta: float, cutoff: int) -> list[np.ndarray]:
    """Operators of losing 0, 1, 2 ... photons when the part ``eta`` of the light passes."""
    out = []
    for k in range(cutoff):
        m = np.zeros((cutoff, cutoff))
        for n in range(k, cutoff):
            m[n - k, n] = math.sqrt(math.comb(n, k) * (1 - eta) ** k * eta ** (n - k)) if (1 - eta > 0 or k == 0) and (eta > 0 or n == k) else 0.0
        if m.any():
            out.append(m)
    return out


def number_probabilities(state: np.ndarray, modes: int) -> np.ndarray:
    """Chance of every photon pattern from a result of ``fock_state``."""
    if state.ndim == modes:
        return np.abs(state) ** 2
    size = state.shape[0] ** modes
    return np.diagonal(state.reshape(size, size)).real.reshape(state.shape[:modes])


def cutoff_study(circuit: LightCircuit, cutoffs: Sequence[int] = (6, 10, 16, 24)) -> list[dict[str, float]]:
    """How the calculation with a cutoff approaches the exact Gaussian one: lost norm, and errors of photon numbers and of the chance of darkness."""
    s, rows = GaussianState.of(circuit), []
    exact, dark = s.photons(), s.number_probability((0,) * circuit.modes)
    for cutoff in cutoffs:
        p = number_probabilities(fock_state(circuit, cutoff), circuit.modes)
        mean = np.array([(p.sum(axis=tuple(k for k in range(p.ndim) if k != m)) * np.arange(cutoff)).sum() for m in range(p.ndim)])
        rows.append({"cutoff": cutoff, "modes": circuit.modes, "lost": float(1 - p.sum()), "photon_error": float(np.abs(mean - exact).max()), "dark_error": float(abs(p[(0,) * p.ndim] - dark))})
    return rows


# ------------------------------------------------------------------ single photons
def permanent(a: np.ndarray) -> complex:
    """Sum of the products over all permutations, without signs (Glynn's formula)."""
    n = len(a)
    if n == 0:
        return 1.0 + 0j
    if n > 20:
        raise ResourceLimitExceeded("at most 20 photons")
    signs, sums, total, sign = np.ones(n), a.sum(axis=0).astype(complex), 0j, 1
    for g in range(1, 1 << (n - 1)):
        total += sign * np.prod(sums)
        k = (g & -g).bit_length()  # Gray code: one sign changes in every step
        signs[k] = -signs[k]
        sums += 2 * signs[k] * a[k]
        sign = -sign
    return complex((total + sign * np.prod(sums)) / 2 ** (n - 1))


def photon_amplitude(unitary: np.ndarray, start: Sequence[int], end: Sequence[int]) -> complex:
    """Amplitude for photons that enter as ``start`` and leave as ``end``; ``unitary[out, in]`` acts on single photons."""
    if sum(start) != sum(end):
        return 0j
    rows, cols = ([m for m, k in enumerate(x) for _ in range(k)] for x in (end, start))
    scale = math.sqrt(math.prod(math.factorial(k) for k in (*start, *end)))
    return permanent(np.asarray(unitary)[np.ix_(rows, cols)]) / scale


def _mix(modes: int, a: int, b: int, reflect: float) -> np.ndarray:
    """Beam splitter that reflects the part ``reflect``; light reflected on the side of ``b`` changes its sign."""
    u, r, t = np.eye(modes), math.sqrt(reflect), math.sqrt(1 - reflect)
    u[np.ix_([a, b], [a, b])] = [[r, t], [t, -r]]
    return u


def postselected_cz() -> dict[str, Any]:
    """The controlled-Z gate of two photons with three beam splitters (Ralph and others 2002). It works in one of nine cases, and one can see when."""
    # modes: 0 spare, 1 and 2 the control photon (0, 1), 3 and 4 the target photon (0, 1), 5 spare
    # the minus sign is a phase plate: light reflected on that side of the middle beam splitter comes back with the other sign
    u = _mix(6, 2, 4, 1 / 3) @ _mix(6, 1, 0, 1 / 3) @ _mix(6, 3, 5, 1 / 3) @ np.diag([1, 1, 1, 1, -1, 1])
    places = {b: tuple(int(m == 1 + b[0] or m == 3 + b[1]) for m in range(6)) for b in product((0, 1), repeat=2)}
    gate = np.array([[photon_amplitude(u, places[i], places[o]) for i in places] for o in places])
    return {"gate": gate, "success": float(np.mean(np.sum(np.abs(gate) ** 2, axis=0))), "wanted": np.diag([1, 1, 1, -1])}


def fuse(pairs: np.ndarray | None = None) -> dict[str, Any]:
    """Fusion of two photon pairs: the inner photons meet at a beam splitter and are counted. For the outer photons this is a Bell measurement of the inner ones.

    Returns every pattern of the four detectors with its chance and the state left on the outer photons. Without spare photons half of the cases succeed."""
    pairs = np.eye(2) / math.sqrt(2) if pairs is None else np.asarray(pairs, complex)
    if pairs.shape != (2, 2) or abs(np.linalg.norm(pairs) - 1) > 1e-9:
        raise ValidationError("give the 2 by 2 amplitudes of a normalised pair")
    u = np.zeros((4, 4))  # inner photon A uses modes 0, 1 for its two states, B uses 2, 3; equal states meet
    for a, b in ((0, 2), (1, 3)):
        u[np.ix_([a, b], [a, b])] = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    inner = {(i, j): tuple(int(m == i or m == 2 + j) for m in range(4)) for i, j in product((0, 1), repeat=2)}
    rows = []
    for end in (p for p in product(range(3), repeat=4) if sum(p) == 2):
        left = np.zeros((2, 2), complex)  # outer photons
        for (i, j), start in inner.items():
            left += photon_amplitude(u, start, end) * np.outer(pairs[:, i], pairs[:, j])
        chance = float(np.sum(np.abs(left) ** 2))
        if chance > 1e-15:
            state = left / math.sqrt(chance)
            entangled = 2 * abs(np.linalg.det(state))
            rows.append({"detectors": end, "chance": chance, "state": state, "concurrence": float(entangled), "success": bool(entangled > 1e-9)})
    return {"patterns": rows, "success": sum(r["chance"] for r in rows if r["success"])}


__all__ = ["GATES", "LightCircuit", "LightDevice", "GaussianState", "loop_hafnian", "gaussian_boson_sampling", "fock_state", "loss_kraus", "number_probabilities", "cutoff_study", "permanent",
           "photon_amplitude", "postselected_cz", "fuse"]
