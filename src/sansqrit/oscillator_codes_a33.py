"""One qubit stored in one oscillator: binomial, cat and GKP codes.

Binomial and cat codes notice a lost photon from the parity of the photon number. ``OscillatorCode`` holds the code words, the errors and the
correction, and gives exact fidelities. ``simulate`` repeats loss, syndrome and correction with random numbers and reports how often the stored
qubit was wrong, with a 95% interval, and how long the decoder took. GKP codes notice small shifts of x and p; ``gkp_error_rate`` has the exact answer.

These are models of the stored states with perfect syndrome measurements. A real device also makes errors while it measures.
"""
from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .light_a33 import loss_kraus


def _interval(k: int, n: int) -> tuple[float, float]:
    """95% interval of a rate (Wilson)."""
    z, p = 1.959963984540054, k / n
    middle, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, middle - half), min(1.0, middle + half)


@dataclass(frozen=True)
class OscillatorCode:
    """Two code words (columns) on ``levels`` photon numbers. ``spacing``: photon numbers modulo this are the syndrome."""

    name: str
    words: np.ndarray
    spacing: int

    @property
    def levels(self) -> int:
        return self.words.shape[0]

    def photons(self) -> float:
        """Average photon number of the code words."""
        return float(np.mean(np.arange(self.levels) @ np.abs(self.words) ** 2))

    def recoveries(self, eta: float) -> dict[int, np.ndarray]:
        """For each syndrome the operation (2 by levels) that gives the qubit back.

        The most likely error with this syndrome is undone. If it bent the code words, the closest rotation is used, not an exact inverse."""
        out: dict[int, np.ndarray] = {}
        n = np.arange(self.levels)
        for error in loss_kraus(eta, self.levels):
            bent = error @ self.words
            weight = np.abs(bent) ** 2
            if weight.sum() < 1e-14:
                continue
            at = int(n[np.argmax(weight.sum(axis=1))]) % self.spacing
            if at not in out:
                u, _, v = np.linalg.svd(bent, full_matrices=False)
                out[at] = (u @ v).conj().T
        return out

    def _joint(self, eta: float) -> tuple[list[np.ndarray], list[int]]:
        """Every error followed by syndrome and correction, as 2 by 2 matrices on the qubit, and how much leaves the code."""
        recover, n, out, syndromes = self.recoveries(eta), np.arange(self.levels), [], []
        for error in loss_kraus(eta, self.levels):
            for s, r in recover.items():
                m = r @ np.where((n % self.spacing == s)[:, None], error @ self.words, 0)
                if np.abs(m).max() > 1e-12:
                    out.append(m)
                    syndromes.append(s)
        return out, syndromes

    def fidelity(self, eta: float, *, correct: bool = True) -> float:
        """Average over all qubit states of the fidelity after losing the part 1 - ``eta`` of the light. What leaves the code counts as wrong."""
        if not 0 < eta <= 1:
            raise ValidationError("eta is the part of the light that stays, above 0 and up to 1")
        ms = self._joint(eta)[0] if correct else [self.words.conj().T @ e @ self.words for e in loss_kraus(eta, self.levels)]
        entanglement = sum(abs(np.trace(m)) ** 2 for m in ms) / 4
        kept = sum(np.trace(m.conj().T @ m).real for m in ms) / 2
        return float((2 * entanglement + kept) / 3)

    def simulate(self, eta: float, *, rounds: int = 1, shots: int = 2000, seed: int = 0) -> dict[str, Any]:
        """Store |0>, |+> or |+i>, lose light, read the syndrome and correct, ``rounds`` times. An error is a wrong answer when the qubit is read."""
        if type(rounds) is not int or not 1 <= rounds <= 1000 or type(shots) is not int or not 1 <= shots <= 1_000_000:
            raise ValidationError("1 to 1000 rounds and 1 to 1,000,000 shots")
        rng, n = np.random.default_rng(seed), np.arange(self.levels)
        errors, recover = [e @ self.words for e in loss_kraus(eta, self.levels)], self.recoveries(eta)
        starts = np.array([[1, 0], [math.sqrt(0.5), math.sqrt(0.5)], [math.sqrt(0.5), 1j * math.sqrt(0.5)]])
        wrong, left, spent, decisions = 0, 0, 0.0, 0
        for shot in range(shots):
            start = starts[shot % 3]
            q = start
            for _ in range(rounds):
                after = [e @ q for e in errors]
                chance = np.array([np.vdot(v, v).real for v in after])
                v = after[rng.choice(len(after), p=chance / chance.sum())]
                by_syndrome = np.bincount(n % self.spacing, np.abs(v) ** 2, self.spacing)
                s = int(rng.choice(self.spacing, p=by_syndrome / by_syndrome.sum()))
                began = time.perf_counter()
                r = recover.get(s)
                spent += time.perf_counter() - began
                decisions += 1
                q = r @ np.where(n % self.spacing == s, v, 0) if r is not None else np.zeros(2)
                size = np.vdot(q, q).real / by_syndrome[s]
                if rng.random() > size:  # the state left the code
                    left += 1
                    q = None
                    break
                q = q / np.linalg.norm(q)
            wrong += bool(rng.random() < (0.5 if q is None else 1 - abs(np.vdot(start, q)) ** 2))
        return {"code": self.name, "rounds": rounds, "shots": shots, "errors": wrong, "rate": wrong / shots, "interval": _interval(wrong, shots), "left_the_code": left, "decoder_seconds": spent / decisions}


def binomial_code(losses: int = 1) -> OscillatorCode:
    """Protects against ``losses`` lost photons. For 1: |0> = (|0> + |4>)/sqrt(2), |1> = |2> (Michael and others 2016)."""
    if type(losses) is not int or not 1 <= losses <= 4:
        raise ValidationError("a binomial code here protects against 1 to 4 losses")
    gap, parts = losses + 1, losses + 1
    words = np.zeros((gap * parts + 1, 2))
    for k in range(parts + 1):
        words[gap * k, k % 2] = math.sqrt(math.comb(parts, k) / 2 ** (parts - 1))
    return OscillatorCode(f"binomial, {losses} loss{'es' if losses > 1 else ''}", words, gap)


def cat_code(alpha: float = 2.0, legs: int = 4, levels: int | None = None) -> OscillatorCode:
    """Sums of ``legs`` coherent states of size ``alpha`` on a circle. 4 legs notice one lost photon, 2 legs none."""
    if legs not in (2, 4, 6) or not isinstance(alpha, (int, float)) or not 0.3 <= alpha <= 5:
        raise ValidationError("a cat code has 2, 4 or 6 legs and alpha from 0.3 to 5")
    levels = levels or int(alpha**2 + 9 * alpha + 12)
    n, half = np.arange(levels), legs // 2
    size = np.exp(-(alpha**2) / 2 + n * math.log(alpha) - 0.5 * np.array([math.lgamma(k + 1) for k in n]))
    words = np.stack([np.where(n % legs == half * b, size, 0) for b in (0, 1)], axis=1)
    lost = 1 - (size**2).sum()
    if lost > 1e-6:
        raise ResourceLimitExceeded(f"{levels} levels cut off the part {lost:.1e} of the cat")
    return OscillatorCode(f"cat, {legs} legs, alpha {alpha:g}", words / np.linalg.norm(words, axis=0), half)


def check_code(code: OscillatorCode, losses: int) -> float:
    """Largest violation of the conditions for correcting up to ``losses`` lost photons: 0 for a perfect code (Knill and Laflamme)."""
    a = np.diag(np.sqrt(np.arange(1, code.levels)), 1)
    powers = [np.linalg.matrix_power(a, k) @ code.words for k in range(losses + 1)]
    worst = 0.0
    for x in powers:
        for y in powers:
            m = x.conj().T @ y
            worst = max(worst, float(np.abs(m - np.trace(m) / 2 * np.eye(2)).max()))
    return worst


# ------------------------------------------------------------------ GKP
def gkp_words(delta: float, *, levels: int = 80) -> np.ndarray:
    """The two GKP code words with peaks of width ``delta``, as amplitudes per photon number (columns)."""
    if not 0.2 <= delta <= 0.6:
        raise ValidationError("delta is the width of the peaks, from 0.2 to 0.6")
    # peaks at sqrt(pi) (2 k + b); damping by exp(-delta^2 n) gives them width and an envelope
    big = 6 * levels
    x = math.sqrt(math.pi) * np.arange(-60, 61)
    v = np.zeros((big, len(x)))  # oscillator functions at the peak positions; the common factor exp(-x^2/2) is inside
    v[0] = math.pi**-0.25 * np.exp(-(x**2) / 2)
    v[1] = math.sqrt(2) * x * v[0]
    for k in range(2, big):
        v[k] = math.sqrt(2 / k) * x * v[k - 1] - math.sqrt((k - 1) / k) * v[k - 2]
    damp = np.exp(-(delta**2) * np.arange(big))
    words = np.stack([damp * v[:, np.arange(-60, 61) % 2 == b].sum(axis=1) for b in (0, 1)], axis=1)
    words /= np.linalg.norm(words, axis=0)
    lost = 1 - np.linalg.norm(words[:levels], axis=0).min() ** 2
    if lost > 1e-3:
        raise ResourceLimitExceeded(f"{levels} levels cut off the part {lost:.1e}; use more levels or a larger delta")
    # smallest change that makes them orthogonal, instead of favouring the first word
    u, _, w = np.linalg.svd(words[:levels], full_matrices=False)
    return u @ w


def gkp_error_rate(sigma: float) -> float:
    """Chance that random shifts of x with spread ``sigma`` flip a perfect GKP qubit after correction."""
    if not sigma > 0:
        raise ValidationError("sigma must be positive")
    half, s = math.sqrt(math.pi) / 2, sigma * math.sqrt(2)
    return float(sum(math.erf((4 * k + 3) * half / s) - math.erf((4 * k + 1) * half / s) for k in range(200)))


def gkp_simulate(sigma: float, *, shots: int = 100_000, rounds: int = 1, seed: int = 0) -> dict[str, Any]:
    """Shift x and p at random, read both modulo sqrt(pi) and shift back by the smaller way. Returns rates of wrong x, wrong p and either."""
    if type(shots) is not int or not 1 <= shots <= 10_000_000 or type(rounds) is not int or not 1 <= rounds <= 1000 or not sigma > 0:
        raise ValidationError("a positive sigma, 1 to 10,000,000 shots and 1 to 1000 rounds")
    rng, unit = np.random.default_rng(seed), math.sqrt(math.pi)
    flips, spent = np.zeros((2, shots), bool), 0.0
    for _ in range(rounds):
        shift = rng.normal(0, sigma, (2, shots))
        syndrome = np.mod(shift, unit)
        began = time.perf_counter()
        back = np.where(syndrome > unit / 2, syndrome - unit, syndrome)
        spent += time.perf_counter() - began
        flips ^= np.rint((shift - back) / unit).astype(np.int64) % 2 == 1
    rows = {"x": flips[0], "p": flips[1], "either": flips[0] | flips[1]}
    return {"sigma": sigma, "rounds": rounds, "shots": shots, **{k: {"rate": float(v.mean()), "interval": _interval(int(v.sum()), shots)} for k, v in rows.items()}, "decoder_seconds": spent / (shots * rounds)}


def compare_codes(etas: Sequence[float] = (0.999, 0.99, 0.95, 0.9)) -> list[dict[str, Any]]:
    """Average fidelity of an unprotected qubit in 0 or 1 photons, and of the codes, for the same loss. Codes are not always better."""
    plain = OscillatorCode("0 or 1 photons", np.eye(2), 1)
    rows = []
    for eta in etas:
        rows.append({"eta": eta, plain.name: plain.fidelity(eta, correct=False), **{c.name: c.fidelity(eta) for c in (binomial_code(1), binomial_code(2), cat_code(2.0))}})
    return rows


__all__ = ["OscillatorCode", "binomial_code", "cat_code", "check_code", "gkp_words", "gkp_error_rate", "gkp_simulate", "compare_codes"]
